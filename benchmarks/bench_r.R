#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle & benchmark for windsolar-rs.
#
# Uses ONLY pre-installed packages: base, stats, utils, Matrix, data.table.
# Zero install.packages() calls. Zero calls to Rust or Python.
#
# Implements from primary literature (matching docs/MATH_SPEC.md & bench_python.py):
#   - Spencer (1971) / Duffie & Beckman (2013) solar zenith, azimuth, EoT, Kasten-Young AM
#   - Erbs, Klein & Duffie (1982) and Maxwell (1987) NREL DISC decomposition
#   - Hay & Davies (1980) anisotropic plane-of-array (POA) irradiance
#   - Dobos (2014) NREL PVWatts v5 cell temp, DC output, inverter efficiency & clipping
#   - 2-parameter Weibull MLE via stats::uniroot (parity) & cache-local Newton-Raphson (scale),
#     independently cross-checked against stats::optim + stats::dweibull
#   - IEC 61400-12-1 natural cubic-spline turbine power curve via stats::splinefun
#   - Jensen (1983) / Katic (1986) wake-loss array efficiency with exact circle overlap
#   - Hirth (2013) capacity factor, capture price, value factor & covariance decomposition
#   - 30-year Circular Block Bootstrap (O(1) doubled prefix sums + Matrix sparse-dense product)
#     with Hyndman & Fan (1996) Type-7 quantiles & CVaR
#
# Outputs: benchmarks/r_results.json

suppressPackageStartupMessages({
  library(stats)
  library(utils)
  library(Matrix)
  library(data.table)
})

# ---------------------------------------------------------------------------
# Physical constants & default turbine spec (matching docs/MATH_SPEC.md)
# ---------------------------------------------------------------------------
SOLAR_CONSTANT_W_M2       <- 1367.0
STD_PRESSURE_PA           <- 101325.0
STD_AIR_DENSITY_KG_M3     <- 1.225
DRY_AIR_GAS_CONSTANT      <- 287.058
DEFAULT_MIN_COS_ZENITH    <- 0.065
DEFAULT_RB_MAX_ZENITH_DEG <- 85.0
PVWATTS_T_REF_C           <- 25.0
PVWATTS_G_REF_W_M2        <- 1000.0
PVWATTS_INV_EFF_REF       <- 0.9637
JENSEN_WAKE_DECAY_ONSHORE <- 0.075

TURBINE_RATED_KW          <- 3400.0
TURBINE_ROTOR_D_M         <- 130.0
TURBINE_HUB_H_M           <- 110.0
TURBINE_CUT_IN            <- 3.0
TURBINE_CUT_OUT           <- 25.0
TURBINE_KNOTS_V           <- c(3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 15.0, 25.0)
TURBINE_KNOTS_P           <- c(0.0, 180.0, 420.0, 780.0, 1280.0, 1920.0, 2650.0, 3200.0, 3400.0, 3400.0, 3400.0)
TURBINE_CT                <- 0.8
ANEMOMETER_HEIGHT_M       <- 10.0
SHEAR_ALPHA               <- 1.0 / 7.0

DEG_TO_RAD <- pi / 180.0
RAD_TO_DEG <- 180.0 / pi
TWO_PI     <- 2.0 * pi

# ---------------------------------------------------------------------------
# Minimal RFC 8259 JSON serializer in base R (no jsonlite required)
# ---------------------------------------------------------------------------
json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_scalar_num <- function(v, is_int = FALSE) {
  if (is.na(v) || !is.finite(v)) {
    return("null")
  }
  num <- as.numeric(v)
  if (num == 0.0) {
    return("0")
  }
  if (is_int) {
    return(sprintf("%.0f", num))
  }
  # IEEE-754 binary64 round-trip precision
  sprintf("%.17g", num)
}

to_json <- function(x, indent = 0L) {
  pad_inner <- strrep("  ", indent + 1L)
  pad_outer <- strrep("  ", indent)

  if (is.null(x)) {
    return("null")
  }
  force_array <- inherits(x, "AsIs")
  if (force_array) {
    x <- unclass(x)
  }

  if (is.list(x)) {
    nms <- names(x)
    n <- length(x)
    if (n == 0L) {
      return(if (!is.null(nms)) "{}" else "[]")
    }
    if (!is.null(nms) && !force_array) {
      parts <- character(n)
      for (i in seq_len(n)) {
        key_s <- json_escape_string(nms[i])
        val_s <- to_json(x[[i]], indent + 1L)
        parts[i] <- paste0(pad_inner, key_s, ": ", val_s)
      }
      return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad_outer, "}"))
    } else {
      parts <- character(n)
      for (i in seq_len(n)) {
        parts[i] <- paste0(pad_inner, to_json(x[[i]], indent + 1L))
      }
      return(paste0("[\n", paste(parts, collapse = ",\n"), "\n", pad_outer, "]"))
    }
  }

  n <- length(x)
  if (n == 0L) {
    return("[]")
  }

  if (n > 1L || force_array) {
    if (is.logical(x)) {
      vals <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
    } else if (is.integer(x)) {
      vals <- vapply(x, json_scalar_num, character(1L), is_int = TRUE)
    } else if (is.numeric(x)) {
      vals <- vapply(x, json_scalar_num, character(1L), is_int = FALSE)
    } else if (is.character(x)) {
      vals <- ifelse(is.na(x), "null", vapply(x, json_escape_string, character(1L)))
    } else {
      stop("Unsupported vector type for JSON serialization: ", typeof(x))
    }
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }

  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    return(json_scalar_num(x, is_int = TRUE))
  }
  if (is.numeric(x)) {
    return(json_scalar_num(x, is_int = FALSE))
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_string(x))
  }
  stop("Unsupported scalar type for JSON serialization: ", typeof(x))
}

# ---------------------------------------------------------------------------
# Helpers & Turbine Cubic Spline
# ---------------------------------------------------------------------------
standard_pressure_pa <- function(elevation_m) {
  STD_PRESSURE_PA * (1.0 - 2.25577e-5 * elevation_m)^5.25588
}

build_turbine_spline <- function() {
  stats::splinefun(TURBINE_KNOTS_V, TURBINE_KNOTS_P, method = "natural")
}

eval_turbine_kw <- function(spline_fn, v_hub, air_density) {
  v_eq <- v_hub * (air_density / STD_AIR_DENSITY_KG_M3)^(1.0 / 3.0)
  out <- numeric(length(v_eq))
  in_env <- (v_eq >= TURBINE_CUT_IN) & (v_eq <= TURBINE_CUT_OUT)
  if (any(in_env)) {
    vals <- spline_fn(v_eq[in_env])
    vals[vals < 0.0] <- 0.0
    vals[vals > TURBINE_RATED_KW] <- TURBINE_RATED_KW
    out[in_env] <- vals
  }
  out
}

# ---------------------------------------------------------------------------
# Solar Physics (Spencer 1971, Erbs 1982, DISC 1987, Hay-Davies 1980, PVWatts v5)
# ---------------------------------------------------------------------------
solar_physics_vec <- function(
    doy,
    hour_utc,
    lat_deg,
    lon_deg,
    elev_m,
    ghi,
    temp_air_c,
    wind_speed_m_s,
    capacity_mw,
    tilt_deg,
    azimuth_deg,
    model = "erbs",
    albedo = 0.2,
    dc_ac_ratio = 1.20,
    inv_eff_nom = 0.96,
    gamma_pdc = -0.0047,
    loss_frac = 0.1408,
    need_details = TRUE
) {
  n_obs <- length(ghi)
  pressure_pa <- standard_pressure_pa(elev_m)

  # Broadcast site-level vectors explicitly (column-major safe)
  if (length(lat_deg) != n_obs) {
    n_sites <- length(lat_deg)
    n_hours <- n_obs %/% n_sites
    lat_deg     <- rep(lat_deg, each = n_hours)
    lon_deg     <- rep(lon_deg, each = n_hours)
    pressure_pa <- rep(pressure_pa, each = n_hours)
    capacity_mw <- rep(capacity_mw, each = n_hours)
    tilt_deg    <- rep(tilt_deg, each = n_hours)
    azimuth_deg <- rep(azimuth_deg, each = n_hours)
  }

  b <- (TWO_PI / 365.0) * (doy - 1.0 + (hour_utc - 12.0) / 24.0)
  sin_b  <- sin(b)
  cos_b  <- cos(b)
  b2     <- 2.0 * b
  sin_2b <- sin(b2)
  cos_2b <- cos(b2)
  b3     <- 3.0 * b
  sin_3b <- sin(b3)
  cos_3b <- cos(b3)

  e0 <- 1.000110 + 0.034221 * cos_b + 0.001280 * sin_b + 0.000719 * cos_2b + 0.000077 * sin_2b
  g_on <- SOLAR_CONSTANT_W_M2 * e0

  dec <- 0.006918 - 0.399912 * cos_b + 0.070257 * sin_b -
    0.006758 * cos_2b + 0.000907 * sin_2b -
    0.002697 * cos_3b + 0.001480 * sin_3b

  eot <- 229.18 * (0.000075 + 0.001868 * cos_b - 0.032077 * sin_b -
    0.014615 * cos_2b - 0.04089 * sin_2b)

  tst <- 60.0 * hour_utc + 4.0 * lon_deg + eot
  omega_raw <- DEG_TO_RAD * (tst / 4.0 - 180.0)
  omega <- ((omega_raw + pi) %% TWO_PI) - pi
  omega[omega <= -pi] <- pi

  phi <- lat_deg * DEG_TO_RAD
  sin_phi   <- sin(phi)
  cos_phi   <- cos(phi)
  sin_dec   <- sin(dec)
  cos_dec   <- cos(dec)
  sin_omega <- sin(omega)
  cos_omega <- cos(omega)

  cos_z <- sin_phi * sin_dec + cos_phi * cos_dec * cos_omega
  cos_z[cos_z > 1.0] <- 1.0
  cos_z[cos_z < -1.0] <- -1.0
  zenith_rad <- acos(cos_z)
  zenith_deg <- zenith_rad * RAD_TO_DEG
  sin_z <- sin(zenith_rad)

  y_s <- -cos_dec * sin_omega
  x_s <- cos_phi * sin_dec - sin_phi * cos_dec * cos_omega
  az_rad <- atan2(y_s, x_s) %% TWO_PI
  az_rad[(x_s * x_s + y_s * y_s) < 1e-30] <- pi

  day_z <- zenith_deg < 90.0
  am_rel <- NULL
  am_abs <- NULL
  if (need_details || model == "disc") {
    am_rel <- rep(NA_real_, n_obs)
    am_abs <- rep(NA_real_, n_obs)
    if (any(day_z)) {
      zd <- zenith_deg[day_z]
      cz <- cos_z[day_z]
      amr <- 1.0 / (cz + 0.50572 * (96.07995 - zd)^(-1.6364))
      am_rel[day_z] <- amr
      am_abs[day_z] <- amr * (pressure_pa[day_z] / STD_PRESSURE_PA)
    }
  }

  # GHI decomposition
  active <- (ghi > 0.0) & (cos_z > 0.0)
  mu <- pmax(cos_z, DEFAULT_MIN_COS_ZENITH)
  dni <- numeric(n_obs)
  dhi <- numeric(n_obs)

  if (model == "erbs") {
    if (any(active)) {
      ga <- ghi[active]
      go <- g_on[active]
      ma <- mu[active]
      cza <- cos_z[active]
      ka <- ga / (go * ma)
      ka[ka < 0.0] <- 0.0
      ka[ka > 1.0] <- 1.0

      kd <- rep(0.165, length(ka))
      i_low <- ka <= 0.22
      i_mid <- (!i_low) & (ka <= 0.80)
      if (any(i_low)) {
        kd[i_low] <- 1.0 - 0.09 * ka[i_low]
      }
      if (any(i_mid)) {
        km <- ka[i_mid]
        kd[i_mid] <- 0.9511 + km * (-0.1604 + km * (4.388 + km * (-16.638 + 12.336 * km)))
      }

      dhi_a <- kd * ga
      dni_a <- (ga - dhi_a) / ma
      cap <- dni_a > go
      if (any(cap)) {
        dni_a[cap] <- go[cap]
        dhi_a[cap] <- pmax(0.0, ga[cap] - go[cap] * cza[cap])
      }
      dni[active] <- dni_a
      dhi[active] <- dhi_a
    }
  } else if (model == "disc") {
    act_d <- active & day_z
    if (any(act_d)) {
      ga <- ghi[act_d]
      go <- g_on[act_d]
      ma <- mu[act_d]
      cza <- cos_z[act_d]
      ka <- ga / (go * ma)
      ka[ka < 0.0] <- 0.0
      ka[ka > 1.0] <- 1.0

      ama <- am_abs[act_d]
      amp <- pmin(ama, 12.0)
      k_nc <- 0.866 + amp * (-0.122 + amp * (0.0121 + amp * (-0.000653 + 0.0000144 * amp)))

      n_a <- length(ka)
      a_c <- numeric(n_a)
      b_c <- numeric(n_a)
      c_c <- numeric(n_a)
      lo_kt <- ka <= 0.60
      hi_kt <- !lo_kt
      if (any(lo_kt)) {
        kl <- ka[lo_kt]
        a_c[lo_kt] <- 0.512 + kl * (-1.56 + kl * (2.286 - 2.222 * kl))
        b_c[lo_kt] <- 0.370 + 0.962 * kl
        c_c[lo_kt] <- -0.280 + kl * (0.932 - 2.048 * kl)
      }
      if (any(hi_kt)) {
        kh <- ka[hi_kt]
        a_c[hi_kt] <- -5.743 + kh * (21.77 + kh * (-27.49 + 11.56 * kh))
        b_c[hi_kt] <- 41.40 + kh * (-118.5 + kh * (66.05 + 31.90 * kh))
        c_c[hi_kt] <- -47.01 + kh * (184.2 + kh * (-222.0 + 73.81 * kh))
      }

      delta_kn <- a_c + b_c * exp(c_c * ama)
      kn <- pmax(0.0, k_nc - delta_kn)
      dni_a <- pmin(go * kn, ga / ma)
      dhi_a <- pmax(0.0, ga - dni_a * cza)
      dni[act_d] <- dni_a
      dhi[act_d] <- dhi_a
    }
  } else {
    stop("Unknown decomposition model: ", model)
  }

  # Hay & Davies (1980) POA
  beta <- tilt_deg * DEG_TO_RAD
  sin_beta <- sin(beta)
  cos_beta <- cos(beta)
  gamma_p <- azimuth_deg * DEG_TO_RAD
  cos_aoi <- cos_z * cos_beta + sin_z * sin_beta * cos(az_rad - gamma_p)
  cos_aoi[cos_aoi > 1.0] <- 1.0
  cos_aoi[cos_aoi < -1.0] <- -1.0
  cos_aoi_pos <- pmax(cos_aoi, 0.0)

  cos_z_pos <- cos_z > 0.0
  poa_direct <- numeric(n_obs)
  rb <- numeric(n_obs)
  if (any(cos_z_pos)) {
    poa_direct[cos_z_pos] <- dni[cos_z_pos] * cos_aoi_pos[cos_z_pos]
    cos_z_cap <- cos(DEFAULT_RB_MAX_ZENITH_DEG * DEG_TO_RAD)
    rb[cos_z_pos] <- cos_aoi_pos[cos_z_pos] / pmax(cos_z[cos_z_pos], cos_z_cap)
  }
  ai <- dni / g_on
  ai[ai < 0.0] <- 0.0
  ai[ai > 1.0] <- 1.0
  poa_sky <- dhi * (ai * rb + (1.0 - ai) * 0.5 * (1.0 + cos_beta))
  poa_ground <- ghi * albedo * 0.5 * (1.0 - cos_beta)
  poa_global <- poa_direct + poa_sky + poa_ground

  # PVWatts v5 thermal, DC & inverter clipping AC power
  t_mod <- poa_global * exp(-3.56 + (-0.0750) * wind_speed_m_s) + temp_air_c
  t_cell <- t_mod + (poa_global / PVWATTS_G_REF_W_M2) * 3.0

  dc_cap_kw <- capacity_mw * 1000.0 * dc_ac_ratio
  p_dc <- pmax(
    0.0,
    (poa_global / PVWATTS_G_REF_W_M2) * dc_cap_kw * (1.0 + gamma_pdc * (t_cell - PVWATTS_T_REF_C))
  )
  p_dc_net <- p_dc * (1.0 - loss_frac)

  p_ac0 <- dc_cap_kw / dc_ac_ratio
  p_dc0_inv <- p_ac0 / inv_eff_nom
  zeta <- p_dc_net / p_dc0_inv

  p_ac <- numeric(n_obs)
  p_clip <- numeric(n_obs)
  high <- zeta >= 1.0
  if (any(high)) {
    p_ac[high] <- p_ac0[high]
    p_clip[high] <- p_ac0[high] * (zeta[high] - 1.0)
  }
  mid_idx <- which((zeta > 0.0) & (!high))
  if (length(mid_idx) > 0L) {
    zm <- zeta[mid_idx]
    eta <- (inv_eff_nom / PVWATTS_INV_EFF_REF) * (-0.0162 * zm - 0.0059 / zm + 0.9858)
    ok <- eta > 0.0
    if (any(ok)) {
      ok_idx <- mid_idx[ok]
      p_ac[ok_idx] <- eta[ok] * p_dc_net[ok_idx]
    }
  }

  if (!need_details) {
    return(list(
      poa_global_w_m2 = poa_global,
      p_ac_kw = p_ac,
      clipped_kw = p_clip
    ))
  }

  list(
    zenith_deg = zenith_deg,
    azimuth_deg = az_rad * RAD_TO_DEG,
    air_mass_relative = am_rel,
    air_mass_absolute = am_abs,
    dni_w_m2 = dni,
    dhi_w_m2 = dhi,
    poa_global_w_m2 = poa_global,
    aoi_deg = acos(cos_aoi) * RAD_TO_DEG,
    cell_temp_c = t_cell,
    p_dc_kw = p_dc,
    p_ac_kw = p_ac,
    clipped_kw = p_clip
  )
}

# ---------------------------------------------------------------------------
# Wind Physics: Weibull MLE, Jensen/Katic Wake Model
# ---------------------------------------------------------------------------
fit_weibull_mle_uniroot <- function(speeds, calm_threshold = NULL) {
  if (!is.null(calm_threshold)) {
    pos <- speeds[speeds > calm_threshold]
    n_calm <- length(speeds) - length(pos)
  } else {
    if (any(speeds <= 0.0)) {
      stop("Non-positive wind speed under RejectNonPositive")
    }
    pos <- speeds
    n_calm <- 0L
  }

  n <- length(pos)
  log_v <- log(pos)
  max_x <- max(log_v)
  sum_x <- sum(log_v)
  shifted_x <- log_v - max_x
  mean_sx <- mean(shifted_x)

  score_fn <- function(log_k) {
    k_val <- exp(log_k)
    u <- exp(k_val * shifted_x)
    w_tot <- sum(u)
    mu <- sum(u * shifted_x) / w_tot
    exp(-log_k) + mean_sx - mu
  }

  k0 <- pi / (sqrt(6.0) * stats::sd(log_v))
  lo <- log(k0)
  hi <- lo
  val <- score_fn(lo)
  if (val > 0.0) {
    while (score_fn(hi) > 0.0) {
      lo <- hi
      hi <- hi + 1.0
    }
  } else if (val < 0.0) {
    while (score_fn(lo) < 0.0) {
      hi <- lo
      lo <- lo - 1.0
    }
  }

  root <- stats::uniroot(score_fn, lower = lo, upper = hi, tol = 1e-15, maxiter = 200L)
  k_hat <- exp(root$root)
  u <- exp(k_hat * shifted_x)
  w_tot <- sum(u)
  ln_c <- max_x + log(w_tot / n) / k_hat
  c_hat <- exp(ln_c)

  z <- u * (n / w_tot)
  delta <- log_v - ln_c
  i_kk <- n / (k_hat * k_hat) + sum(z * delta * delta)
  i_kc <- -(k_hat / c_hat) * sum(z * delta)
  i_cc <- (n * k_hat * k_hat) / (c_hat * c_hat)
  det_i <- i_kk * i_cc - i_kc * i_kc
  se_k <- sqrt(i_cc / det_i)
  se_c <- sqrt(i_kk / det_i)
  cov_kc <- -i_kc / det_i

  ll <- n * log(k_hat) - n * k_hat * ln_c + (k_hat - 1.0) * sum_x - n
  aic <- 4.0 - 2.0 * ll
  bic <- 2.0 * log(n) - 2.0 * ll
  bias_k <- if (n >= 3L) k_hat * (n - 2.0) / (n - 0.68) else k_hat
  g1 <- gamma(1.0 + 1.0 / k_hat)
  g2 <- gamma(1.0 + 2.0 / k_hat)
  g3 <- gamma(1.0 + 3.0 / k_hat)

  list(
    n_valid = as.integer(n),
    n_censored_calm = as.integer(n_calm),
    shape_k = k_hat,
    scale_c = c_hat,
    bias_corrected_k = bias_k,
    std_err_k = se_k,
    std_err_c = se_c,
    cov_kc = cov_kc,
    log_likelihood = ll,
    aic = aic,
    bic = bic,
    mean_speed = c_hat * g1,
    variance = max(0.0, c_hat * c_hat * (g2 - g1 * g1)),
    mean_power_density_w_m2 = 0.5 * STD_AIR_DENSITY_KG_M3 * (c_hat^3) * g3
  )
}

fit_weibull_mle_matrix_nr <- function(speeds_mat, max_iter = 100L, tol_grad = 1e-13, tol_step = 1e-13) {
  # speeds_mat: numeric matrix (n_hours x n_sites), column-major L2-cache-friendly NR
  # Matches Rust NewtonConfig defaults (max_iter=100, tol_grad=1e-13, tol_step=1e-13).
  n_h <- nrow(speeds_mat)
  n_s <- ncol(speeds_mat)
  k_out <- numeric(n_s)
  c_out <- numeric(n_s)
  c_init <- pi / sqrt(6.0)
  inv_nh <- 1.0 / n_h
  inv_nh_m1 <- 1.0 / (n_h - 1.0)

  for (j in seq_len(n_s)) {
    lv <- log(speeds_mat[, j])
    max_x <- max(lv)
    sx <- lv - max_x
    mean_sx <- sum(sx) * inv_nh
    d0 <- sx - mean_sx
    sd_x <- sqrt(sum(d0 * d0) * inv_nh_m1)
    theta <- min(max(log(c_init / sd_x), -700.0), 700.0)

    converged <- FALSE
    for (iter in seq_len(max_iter)) {
      k_val <- exp(theta)
      u <- exp(k_val * sx)
      w <- sum(u)
      mu <- sum(u * sx) / w
      inv_k <- exp(-theta)
      h <- inv_k + mean_sx - mu
      dd <- sx - mu
      var_w <- sum(u * dd * dd) / w
      hp <- -inv_k - k_val * var_w
      step <- h / hp
      if (step > 2.0) {
        step <- 2.0
      } else if (step < -2.0) {
        step <- -2.0
      }
      next_theta <- min(max(theta - step, -700.0), 700.0)
      k_next <- exp(next_theta)
      step_ok <- abs(k_next - k_val) <= tol_step * (1.0 + k_val)
      theta <- next_theta
      if (abs(h) <= tol_grad && step_ok) {
        converged <- TRUE
        break
      }
    }

    k_val <- exp(theta)
    u <- exp(k_val * sx)
    w <- sum(u)
    if (!converged) {
      res <- abs(exp(-theta) + mean_sx - sum(u * sx) / w)
      if (res > tol_grad) {
        stop(sprintf("fit_weibull_mle_matrix_nr failed to converge for site %d (|h| = %.3e)", j, res))
      }
    }
    c_out[j] <- exp(max_x + log(w * inv_nh) / k_val)
    k_out[j] <- k_val
  }

  list(k = k_out, c = c_out)
}

circle_overlap_fraction_vec <- function(r1, r2, d) {
  n <- length(d)
  out <- numeric(n)
  inv_area <- 1.0 / (pi * r1 * r1)
  no_ov <- d >= (r1 + r2)
  full_ov <- d <= abs(r1 - r2)
  if (any(full_ov)) {
    r_min <- pmin(r1, r2[full_ov])
    val <- (pi * r_min * r_min) * inv_area
    val[val < 0.0] <- 0.0
    val[val > 1.0] <- 1.0
    out[full_ov] <- val
  }
  part <- (!no_ov) & (!full_ov)
  if (any(part)) {
    rp <- r2[part]
    dp <- d[part]
    r1_sq <- r1 * r1
    r2_sq <- rp * rp
    d_sq <- dp * dp
    c1 <- (d_sq + r1_sq - r2_sq) / (2.0 * dp * r1)
    c1[c1 > 1.0] <- 1.0
    c1[c1 < -1.0] <- -1.0
    c2 <- (d_sq + r2_sq - r1_sq) / (2.0 * dp * rp)
    c2[c2 > 1.0] <- 1.0
    c2[c2 < -1.0] <- -1.0
    lam <- pmax(0.0, (-dp + r1 + rp) * (dp + r1 - rp) * (dp - r1 + rp) * (dp + r1 + rp))
    area <- r1_sq * acos(c1) + r2_sq * acos(c2) - 0.5 * sqrt(lam)
    val <- area * inv_area
    val[val < 0.0] <- 0.0
    val[val > 1.0] <- 1.0
    out[part] <- val
  }
  out
}

evaluate_farm_wake_vec <- function(
    coords,
    v_hub,
    wind_dir_deg,
    air_density,
    spline_fn,
    wake_decay_k = JENSEN_WAKE_DECAY_ONSHORE,
    ct = TURBINE_CT,
    return_deficits = TRUE
) {
  n_t <- nrow(coords)
  n_obs <- length(v_hub)
  r0 <- 0.5 * TURBINE_ROTOR_D_M
  base_def <- 1.0 - sqrt(1.0 - ct)

  theta_w <- wind_dir_deg * DEG_TO_RAD
  sin_w <- sin(theta_w)
  cos_w <- cos(theta_w)
  u_dx <- -sin_w
  u_dy <- -cos_w
  u_cx <- cos_w
  u_cy <- -sin_w

  net_kw <- numeric(n_obs)
  deficits_mat <- if (return_deficits) matrix(0.0, nrow = n_obs, ncol = n_t) else NULL

  # Accumulate turbine-by-turbine to avoid allocating an (n_obs x n_t) intermediate matrix at scale
  for (j in seq_len(n_t)) {
    dv_sq <- numeric(n_obs)
    for (i in seq_len(n_t)) {
      if (i == j) next
      rx <- coords[j, 1L] - coords[i, 1L]
      ry <- coords[j, 2L] - coords[i, 2L]
      x_ij <- rx * u_dx + ry * u_dy
      down <- which(x_ij > 0.0)
      if (length(down) == 0L) next
      xd <- x_ij[down]
      r_wake <- r0 + wake_decay_k * xd
      d_ij <- abs(rx * u_cx[down] + ry * u_cy[down])
      phi <- circle_overlap_fraction_vec(r0, r_wake, d_ij)
      dv <- base_def * (r0 / r_wake)^2 * phi
      dv_sq[down] <- dv_sq[down] + dv * dv
    }
    def_j <- sqrt(dv_sq)
    if (return_deficits) {
      deficits_mat[, j] <- def_j
    }
    v_eff_j <- v_hub * pmax(0.0, 1.0 - def_j)
    net_kw <- net_kw + eval_turbine_kw(spline_fn, v_eff_j, air_density)
  }

  gross_kw <- n_t * eval_turbine_kw(spline_fn, v_hub, air_density)
  list(gross_kw = gross_kw, net_kw = net_kw, deficits = deficits_mat)
}

# ---------------------------------------------------------------------------
# Economics & 30-Year Circular Block Bootstrap (Doubled Prefix Sums + Matrix)
# ---------------------------------------------------------------------------
market_metrics_vec <- function(gen_mw, price_usd_mwh, capacity_mw, dt_hours = 1.0) {
  e <- gen_mw * dt_hours
  tot_e <- sum(e)
  tot_r <- sum(e * price_usd_mwh)
  n <- length(gen_mw)
  cf <- tot_e / (capacity_mw * n * dt_hours)
  p_base <- mean(price_usd_mwh)
  p_cap <- tot_r / tot_e
  vf <- if (abs(p_base) <= 1e-15) NULL else (p_cap / p_base)
  sg <- stats::sd(gen_mw)
  sp <- stats::sd(price_usd_mwh)
  corr <- if (sg > 0.0 && sp > 0.0) stats::cor(gen_mw, price_usd_mwh) else 0.0
  neg_mask <- price_usd_mwh < 0.0
  list(
    total_generation_mwh = tot_e,
    total_revenue_usd = tot_r,
    capacity_factor = cf,
    baseload_price_usd_mwh = p_base,
    capture_price_usd_mwh = p_cap,
    value_factor = vf,
    profile_cost_usd_mwh = p_base - p_cap,
    gen_price_correlation = corr,
    negative_price_hours = as.integer(sum(neg_mask)),
    curtailed_revenue_delta_usd = sum(e[neg_mask] * (-price_usd_mwh[neg_mask]))
  )
}

summarize_quantiles <- function(samples) {
  s <- sort(samples)
  b <- length(s)
  mn <- mean(s)
  sd_val <- if (b >= 2L) stats::sd(s) else 0.0
  qs <- stats::quantile(
    s,
    probs = c(0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99),
    type = 7,
    names = FALSE
  )
  k90 <- max(1L, as.integer(floor(0.10 * b)))
  k99 <- max(1L, as.integer(floor(0.01 * b)))
  list(
    mean = mn,
    std_dev = sd_val,
    p99 = qs[1L],
    p95 = qs[2L],
    p90 = qs[3L],
    p75 = qs[4L],
    p50 = qs[5L],
    p25 = qs[6L],
    p10 = qs[7L],
    p05 = qs[8L],
    p01 = qs[9L],
    cvar_p90 = mean(s[seq_len(k90)]),
    cvar_p99 = mean(s[seq_len(k99)])
  )
}

compute_circ_block_sums <- function(mat, block_len) {
  # mat: numeric matrix (t_obs x n_sites)
  t_obs <- nrow(mat)
  n_s <- ncol(mat)
  out <- matrix(0.0, nrow = t_obs, ncol = n_s)
  idx_hi <- (block_len + 1L):(t_obs + block_len)
  idx_lo <- seq_len(t_obs)
  tail_idx <- seq_len(block_len)
  for (j in seq_len(n_s)) {
    v <- mat[, j]
    p <- c(0.0, cumsum(c(v, v[tail_idx])))
    out[, j] <- p[idx_hi] - p[idx_lo]
  }
  out
}

circular_block_bootstrap_portfolio <- function(
    gen_mw,
    price_usd_mwh,
    capacities_mw,
    horizon_years = 30L,
    hours_per_year = 8760L,
    block_len_hours = 168L,
    n_reps = 500L,
    discount_rate = 0.06,
    annual_degradation_rate = 0.005,
    seed = 20260101L,
    compute_site_cf = FALSE
) {
  t_obs <- nrow(gen_mw)
  n_sites <- ncol(gen_mw)
  blocks_per_year <- as.integer(ceiling(hours_per_year / block_len_hours))
  n_full <- blocks_per_year - 1L
  tail_len <- hours_per_year - block_len_hours * n_full

  rev_mat <- gen_mw * price_usd_mwh
  b_r_tail <- compute_circ_block_sums(rev_mat, tail_len)
  b_r_full <- if (n_full > 0L) compute_circ_block_sums(rev_mat, block_len_hours) else NULL

  b_e_tail <- NULL
  b_e_full <- NULL
  if (compute_site_cf) {
    b_e_tail <- compute_circ_block_sums(gen_mw, tail_len)
    b_e_full <- if (n_full > 0L) compute_circ_block_sums(gen_mw, block_len_hours) else NULL
  }

  set.seed(as.integer(seed))
  n_draws <- as.integer(n_reps) * as.integer(horizon_years) * blocks_per_year
  starts_all <- sample.int(t_obs, size = n_draws, replace = TRUE)
  dim(starts_all) <- c(blocks_per_year, horizon_years, n_reps)

  degrad <- (1.0 - annual_degradation_rate)^(seq_len(horizon_years) - 1L)
  discount <- (1.0 / (1.0 + discount_rate))^seq_len(horizon_years)
  deg_disc <- degrad * discount
  deg_ann <- degrad / horizon_years

  # Sparse aggregation matrices map (start_idx, rep) -> discounted/degraded weights.
  # Mathematically identical to per-rep block sums, evaluated via sparse-dense Matrix::crossprod.
  j_tail <- rep(seq_len(n_reps), each = horizon_years)
  i_tail <- as.integer(starts_all[blocks_per_year, , ])
  w_npv_tail <- Matrix::sparseMatrix(
    i = i_tail, j = j_tail, x = rep(deg_disc, times = n_reps), dims = c(t_obs, n_reps)
  )
  w_ar_tail <- Matrix::sparseMatrix(
    i = i_tail, j = j_tail, x = rep(deg_ann, times = n_reps), dims = c(t_obs, n_reps)
  )

  site_npv_t <- as.matrix(Matrix::crossprod(w_npv_tail, b_r_tail))
  port_ar <- as.numeric(Matrix::crossprod(w_ar_tail, rowSums(b_r_tail)))

  w_e_tail <- NULL
  w_e_full <- NULL
  site_cf_t <- NULL
  if (compute_site_cf) {
    w_e_tail <- Matrix::sparseMatrix(
      i = i_tail, j = j_tail, x = rep(degrad, times = n_reps), dims = c(t_obs, n_reps)
    )
    site_cf_t <- as.matrix(Matrix::crossprod(w_e_tail, b_e_tail))
  }

  if (n_full > 0L) {
    j_full <- rep(seq_len(n_reps), each = n_full * horizon_years)
    i_full <- as.integer(starts_all[seq_len(n_full), , ])
    x_npv_full <- rep(rep(deg_disc, each = n_full), times = n_reps)
    x_ar_full  <- rep(rep(deg_ann, each = n_full), times = n_reps)

    w_npv_full <- Matrix::sparseMatrix(
      i = i_full, j = j_full, x = x_npv_full, dims = c(t_obs, n_reps)
    )
    w_ar_full <- Matrix::sparseMatrix(
      i = i_full, j = j_full, x = x_ar_full, dims = c(t_obs, n_reps)
    )

    site_npv_t <- site_npv_t + as.matrix(Matrix::crossprod(w_npv_full, b_r_full))
    port_ar <- port_ar + as.numeric(Matrix::crossprod(w_ar_full, rowSums(b_r_full)))

    if (compute_site_cf) {
      x_e_full <- rep(rep(degrad, each = n_full), times = n_reps)
      w_e_full <- Matrix::sparseMatrix(
        i = i_full, j = j_full, x = x_e_full, dims = c(t_obs, n_reps)
      )
      site_cf_t <- site_cf_t + as.matrix(Matrix::crossprod(w_e_full, b_e_full))
    }
  }

  port_npv <- rowSums(site_npv_t)
  site_p90_sum <- 0.0
  for (s in seq_len(n_sites)) {
    site_p90_sum <- site_p90_sum + stats::quantile(site_npv_t[, s], probs = 0.10, type = 7, names = FALSE)
  }

  site_npv_q <- NULL
  site_cf_q <- NULL
  if (n_sites <= 8L) {
    site_npv_q <- lapply(seq_len(n_sites), function(s) summarize_quantiles(site_npv_t[, s]))
    if (compute_site_cf) {
      total_hours <- as.numeric(horizon_years) * as.numeric(hours_per_year)
      site_cf_q <- lapply(seq_len(n_sites), function(s) {
        summarize_quantiles(site_cf_t[, s] / (capacities_mw[s] * total_hours))
      })
    }
  }

  port_npv_q <- summarize_quantiles(port_npv)
  port_ar_q <- summarize_quantiles(port_ar)
  p50 <- port_npv_q$p50

  list(
    site_npv_q = site_npv_q,
    site_cf_q = site_cf_q,
    portfolio_npv_risk = port_npv_q,
    portfolio_annual_revenue_risk = port_ar_q,
    sum_standalone_p90_npv_usd = site_p90_sum,
    diversification_benefit_p90_usd = port_npv_q$p90 - site_p90_sum,
    portfolio_p90_to_p50_ratio = if (abs(p50) > 1e-15) (port_npv_q$p90 / p50) else 0.0
  )
}

# ---------------------------------------------------------------------------
# Fast Columnar CSV Loader via data.table::fread (column-major: n_hours x n_sites)
# ---------------------------------------------------------------------------
load_hourly_csv_columnar <- function(path) {
  cols <- c(
    "site_id", "day_of_year", "hour_utc", "latitude_deg", "longitude_deg",
    "elevation_m", "ghi_w_m2", "temp_air_c", "wind_speed_m_s", "wind_dir_deg",
    "lmp_usd_mwh", "technology", "capacity_mw", "tilt_deg", "azimuth_deg"
  )
  dt <- data.table::fread(
    path,
    select = cols,
    colClasses = list(
      character = c("site_id", "technology"),
      numeric = c(
        "day_of_year", "hour_utc", "latitude_deg", "longitude_deg",
        "elevation_m", "ghi_w_m2", "temp_air_c", "wind_speed_m_s", "wind_dir_deg",
        "lmp_usd_mwh", "capacity_mw", "tilt_deg", "azimuth_deg"
      )
    ),
    data.table = FALSE,
    showProgress = FALSE
  )

  n_rows <- nrow(dt)
  run_ids <- data.table::rleid(dt[["site_id"]])
  n_sites <- as.integer(run_ids[n_rows])
  if (n_rows %% n_sites != 0L) {
    stop(sprintf("Expected rectangular site-hour table, got %d rows for %d sites", n_rows, n_sites))
  }
  n_hours <- as.integer(n_rows %/% n_sites)
  first_idx <- seq.int(1L, n_rows, by = n_hours)
  site_ids <- dt[["site_id"]][first_idx]
  if (length(unique(site_ids)) != n_sites) {
    stop("Site blocks are not contiguous in CSV: ", path)
  }
  techs <- dt[["technology"]][first_idx]

  as_mat <- function(col_name) {
    v <- dt[[col_name]]
    dim(v) <- c(n_hours, n_sites)
    v
  }

  out <- list(
    site_ids = site_ids,
    technology = techs,
    n_sites = n_sites,
    n_hours = n_hours,
    n_rows = as.integer(n_rows),
    lat = dt[["latitude_deg"]][first_idx],
    lon = dt[["longitude_deg"]][first_idx],
    elev = dt[["elevation_m"]][first_idx],
    cap_mw = dt[["capacity_mw"]][first_idx],
    tilt = dt[["tilt_deg"]][first_idx],
    azimuth = dt[["azimuth_deg"]][first_idx],
    doy = as_mat("day_of_year"),
    hour_utc = as_mat("hour_utc"),
    ghi = as_mat("ghi_w_m2"),
    temp = as_mat("temp_air_c"),
    ws = as_mat("wind_speed_m_s"),
    wd = as_mat("wind_dir_deg"),
    lmp = as_mat("lmp_usd_mwh")
  )
  out
}

# ---------------------------------------------------------------------------
# Parity Oracle Pipeline (benchmarks/data/parity.csv)
# ---------------------------------------------------------------------------
run_parity_oracle <- function(path, input_label = path, reps = 1000L, horizon = 30L, block_hours = 168L, seed = 20260101L) {
  t0 <- proc.time()[["elapsed"]]
  data <- load_hourly_csv_columnar(path)
  n <- data$n_hours

  doy <- as.numeric(data$doy[, 1L])
  hour_utc <- as.numeric(data$hour_utc[, 1L])
  lat <- data$lat[1L]
  lon <- data$lon[1L]
  elev <- data$elev[1L]
  cap_mw <- data$cap_mw[1L]
  tilt <- data$tilt[1L]
  azimuth <- data$azimuth[1L]
  ghi <- as.numeric(data$ghi[, 1L])
  temp <- as.numeric(data$temp[, 1L])
  ws <- as.numeric(data$ws[, 1L])
  wd <- as.numeric(data$wd[, 1L])
  lmp <- as.numeric(data$lmp[, 1L])

  erbs <- solar_physics_vec(doy, hour_utc, lat, lon, elev, ghi, temp, ws, cap_mw, tilt, azimuth, model = "erbs", need_details = TRUE)
  disc <- solar_physics_vec(doy, hour_utc, lat, lon, elev, ghi, temp, ws, cap_mw, tilt, azimuth, model = "disc", need_details = TRUE)

  solar_gen_mw <- erbs$p_ac_kw * 1e-3
  solar_metrics <- market_metrics_vec(solar_gen_mw, lmp, cap_mw, 1.0)
  day_mask <- !is.na(erbs$air_mass_relative)

  # Sample hours matching Rust cmd_parity & bench_python.py (0-based hour_idx)
  peak_idx_0 <- which.max(ghi) - 1L
  sample_idx_0 <- integer(0)
  step <- max(1L, n %/% 6L)
  cur <- 0L
  while (cur < n && length(sample_idx_0) < 6L) {
    sample_idx_0 <- c(sample_idx_0, cur)
    cur <- cur + step
  }
  if (!(peak_idx_0 %in% sample_idx_0)) {
    sample_idx_0 <- c(sample_idx_0, peak_idx_0)
  }
  sample_idx_0 <- sort(sample_idx_0)

  sample_hours <- lapply(sample_idx_0, function(i0) {
    i1 <- i0 + 1L
    list(
      hour_idx = as.integer(i0),
      day_of_year = as.integer(doy[i1]),
      hour_utc = hour_utc[i1],
      zenith_deg = erbs$zenith_deg[i1],
      azimuth_deg = erbs$azimuth_deg[i1],
      air_mass_relative = if (is.na(erbs$air_mass_relative[i1])) NULL else erbs$air_mass_relative[i1],
      air_mass_absolute = if (is.na(erbs$air_mass_absolute[i1])) NULL else erbs$air_mass_absolute[i1],
      erbs_dni_w_m2 = erbs$dni_w_m2[i1],
      erbs_dhi_w_m2 = erbs$dhi_w_m2[i1],
      disc_dni_w_m2 = disc$dni_w_m2[i1],
      disc_dhi_w_m2 = disc$dhi_w_m2[i1],
      poa_global_w_m2 = erbs$poa_global_w_m2[i1],
      aoi_deg = erbs$aoi_deg[i1],
      cell_temp_c = erbs$cell_temp_c[i1],
      p_dc_kw = erbs$p_dc_kw[i1],
      p_ac_kw = erbs$p_ac_kw[i1],
      clipped_kw = erbs$clipped_kw[i1]
    )
  })

  # Wind physics
  hub_speeds <- ws * ((TURBINE_HUB_H_M / ANEMOMETER_HEIGHT_M)^SHEAR_ALPHA)
  calm_th <- if (any(ws <= 0.0)) 0.0 else NULL
  wb_hub <- fit_weibull_mle_uniroot(hub_speeds, calm_threshold = calm_th)
  wb_ref <- fit_weibull_mle_uniroot(ws, calm_threshold = calm_th)

  # Independent sanity check via stats::optim + stats::dweibull (Menon log-Gumbel start)
  hub_pos <- hub_speeds[hub_speeds > 0.0]
  lv_pos <- log(hub_pos)
  k0_mom <- pi / (sqrt(6.0) * stats::sd(lv_pos))
  c0_mom <- exp(mean(lv_pos) + 0.5772156649015329 / k0_mom)
  wb_optim <- stats::optim(
    par = c(log(k0_mom), log(c0_mom)),
    fn = function(p) {
      -sum(stats::dweibull(hub_pos, shape = exp(p[1L]), scale = exp(p[2L]), log = TRUE))
    },
    method = "BFGS",
    control = list(reltol = 1e-13, maxit = 200L)
  )
  wb_optim_k <- exp(wb_optim$par[1L])
  wb_optim_c <- exp(wb_optim$par[2L])

  spline_fn <- build_turbine_spline()
  pressure_pa <- standard_pressure_pa(elev)
  rho <- pressure_pa / (DRY_AIR_GAS_CONSTANT * (temp + 273.15))
  spacing <- 7.0 * TURBINE_ROTOR_D_M
  coords_4 <- matrix(c(0.0, spacing, 0.0, spacing, 0.0, 0.0, spacing, spacing), nrow = 4L, ncol = 2L)
  coords_2 <- matrix(c(0.0, spacing, 0.0, 0.0), nrow = 2L, ncol = 2L)

  farm4 <- evaluate_farm_wake_vec(coords_4, hub_speeds, wd, rho, spline_fn, return_deficits = FALSE)
  wind_gross_mwh <- sum(farm4$gross_kw) * 1e-3
  wind_net_mwh <- sum(farm4$net_kw) * 1e-3
  wind_array_eff <- if (wind_gross_mwh > 0.0) min(1.0, max(0.0, wind_net_mwh / wind_gross_mwh)) else 1.0
  wind_cap_mw <- 4.0 * TURBINE_RATED_KW * 1e-3
  wind_gen_mw <- farm4$net_kw * 1e-3
  wind_metrics <- market_metrics_vec(wind_gen_mw, lmp, wind_cap_mw, 1.0)

  # Canonical spline & wake anchors
  sp_vals <- eval_turbine_kw(spline_fn, c(8.0, 8.5, 11.0), rep(STD_AIR_DENSITY_KG_M3, 3L))
  f2 <- evaluate_farm_wake_vec(coords_2, 8.5, 270.0, STD_AIR_DENSITY_KG_M3, spline_fn, return_deficits = TRUE)
  f4 <- evaluate_farm_wake_vec(coords_4, 8.5, 270.0, STD_AIR_DENSITY_KG_M3, spline_fn, return_deficits = FALSE)

  # 30-year Circular Block Bootstrap (independent R Mersenne-Twister RNG)
  gen_pair <- cbind(solar_gen_mw, wind_gen_mw)
  caps_pair <- c(cap_mw, wind_cap_mw)
  risk <- circular_block_bootstrap_portfolio(
    gen_pair, lmp, caps_pair,
    horizon_years = horizon,
    hours_per_year = min(n, 8760L),
    block_len_hours = min(block_hours, n),
    n_reps = reps,
    seed = seed,
    compute_site_cf = TRUE
  )

  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  list(
    metrics = list(
      input = input_label,
      site_id = data$site_ids[1L],
      n_sites = data$n_sites,
      n_rows = data$n_rows,
      n_hours = n,
      solar = list(
        daylight_hours = as.integer(sum(day_mask)),
        mean_zenith_deg = mean(erbs$zenith_deg),
        mean_azimuth_deg = mean(erbs$azimuth_deg),
        mean_air_mass_relative = if (any(day_mask)) mean(erbs$air_mass_relative[day_mask]) else NULL,
        mean_air_mass_absolute = if (any(day_mask)) mean(erbs$air_mass_absolute[day_mask]) else NULL,
        total_ghi_kwh_m2 = sum(ghi) * 1e-3,
        erbs_total_dni_kwh_m2 = sum(erbs$dni_w_m2) * 1e-3,
        erbs_total_dhi_kwh_m2 = sum(erbs$dhi_w_m2) * 1e-3,
        erbs_total_poa_kwh_m2 = sum(erbs$poa_global_w_m2) * 1e-3,
        disc_total_dni_kwh_m2 = sum(disc$dni_w_m2) * 1e-3,
        disc_total_dhi_kwh_m2 = sum(disc$dhi_w_m2) * 1e-3,
        disc_total_poa_kwh_m2 = sum(disc$poa_global_w_m2) * 1e-3,
        mean_cell_temp_c = mean(erbs$cell_temp_c),
        total_dc_mwh = sum(erbs$p_dc_kw) * 1e-3,
        total_ac_mwh = sum(erbs$p_ac_kw) * 1e-3,
        total_clipped_mwh = sum(erbs$clipped_kw) * 1e-3,
        capacity_factor = solar_metrics$capacity_factor,
        baseload_price_usd_mwh = solar_metrics$baseload_price_usd_mwh,
        capture_price_usd_mwh = solar_metrics$capture_price_usd_mwh,
        value_factor = solar_metrics$value_factor,
        profile_cost_usd_mwh = solar_metrics$profile_cost_usd_mwh,
        gen_price_correlation = solar_metrics$gen_price_correlation,
        negative_price_hours = solar_metrics$negative_price_hours,
        curtailed_revenue_delta_usd = solar_metrics$curtailed_revenue_delta_usd,
        sample_hours = sample_hours
      ),
      wind = list(
        n_valid = wb_hub$n_valid,
        n_censored_calm = wb_hub$n_censored_calm,
        weibull_hub_k = wb_hub$shape_k,
        weibull_hub_c = wb_hub$scale_c,
        weibull_hub_bias_corrected_k = wb_hub$bias_corrected_k,
        weibull_hub_se_k = wb_hub$std_err_k,
        weibull_hub_se_c = wb_hub$std_err_c,
        weibull_hub_cov_kc = wb_hub$cov_kc,
        weibull_hub_log_likelihood = wb_hub$log_likelihood,
        weibull_hub_aic = wb_hub$aic,
        weibull_hub_bic = wb_hub$bic,
        weibull_hub_mean_speed = wb_hub$mean_speed,
        weibull_hub_variance = wb_hub$variance,
        weibull_hub_mean_power_density_w_m2 = wb_hub$mean_power_density_w_m2,
        r_stats_optim_weibull_k_check = wb_optim_k,
        r_stats_optim_weibull_c_check = wb_optim_c,
        weibull_ref_k = wb_ref$shape_k,
        weibull_ref_c = wb_ref$scale_c,
        weibull_ref_se_k = wb_ref$std_err_k,
        weibull_ref_se_c = wb_ref$std_err_c,
        weibull_ref_log_likelihood = wb_ref$log_likelihood,
        spline_eval_8ms_kw = sp_vals[1L],
        spline_eval_8_5ms_kw = sp_vals[2L],
        spline_eval_11ms_kw = sp_vals[3L],
        canonical_2turbine_deficit = f2$deficits[1L, 2L],
        canonical_2turbine_array_efficiency = f2$net_kw[1L] / f2$gross_kw[1L],
        canonical_4turbine_array_efficiency = f4$net_kw[1L] / f4$gross_kw[1L],
        gross_generation_mwh = wind_gross_mwh,
        net_generation_mwh = wind_net_mwh,
        mean_array_efficiency = wind_array_eff,
        mean_wake_loss_frac = 1.0 - wind_array_eff,
        capacity_factor = wind_metrics$capacity_factor,
        capture_price_usd_mwh = wind_metrics$capture_price_usd_mwh,
        value_factor = wind_metrics$value_factor,
        profile_cost_usd_mwh = wind_metrics$profile_cost_usd_mwh,
        gen_price_correlation = wind_metrics$gen_price_correlation
      ),
      risk = list(
        horizon_years = as.integer(horizon),
        n_replications = as.integer(reps),
        block_len_hours = as.integer(min(block_hours, n)),
        rng = "R-Mersenne-Twister",
        solar_npv_mean_usd = risk$site_npv_q[[1L]]$mean,
        solar_npv_std_usd = risk$site_npv_q[[1L]]$std_dev,
        solar_npv_p50_usd = risk$site_npv_q[[1L]]$p50,
        solar_npv_p90_usd = risk$site_npv_q[[1L]]$p90,
        solar_npv_p99_usd = risk$site_npv_q[[1L]]$p99,
        solar_cvar_p90_usd = risk$site_npv_q[[1L]]$cvar_p90,
        solar_cf_p50 = risk$site_cf_q[[1L]]$p50,
        solar_cf_p90 = risk$site_cf_q[[1L]]$p90,
        wind_npv_mean_usd = risk$site_npv_q[[2L]]$mean,
        wind_npv_std_usd = risk$site_npv_q[[2L]]$std_dev,
        wind_npv_p50_usd = risk$site_npv_q[[2L]]$p50,
        wind_npv_p90_usd = risk$site_npv_q[[2L]]$p90,
        wind_npv_p99_usd = risk$site_npv_q[[2L]]$p99,
        wind_cvar_p90_usd = risk$site_npv_q[[2L]]$cvar_p90,
        wind_cf_p50 = risk$site_cf_q[[2L]]$p50,
        wind_cf_p90 = risk$site_cf_q[[2L]]$p90,
        portfolio_npv_p50_usd = risk$portfolio_npv_risk$p50,
        portfolio_npv_p90_usd = risk$portfolio_npv_risk$p90,
        portfolio_npv_p99_usd = risk$portfolio_npv_risk$p99,
        diversification_benefit_p90_usd = risk$diversification_benefit_p90_usd
      ),
      elapsed_ms = elapsed_ms
    ),
    elapsed_ms = elapsed_ms
  )
}

# ---------------------------------------------------------------------------
# Full 500-Site x 8,760-Hour (4.38M Site-Hours) Scale Fleet Pipeline
# ---------------------------------------------------------------------------
compute_scale_fleet <- function(data, reps = 500L, horizon = 30L, block_hours = 168L, seed = 20260101L) {
  n_sites <- data$n_sites
  n_hours <- data$n_hours
  tech_lo <- tolower(data$technology)
  is_wind <- grepl("wind", tech_lo, fixed = TRUE) | (tech_lo %in% c("wt", "ws", "wnd"))
  is_solar <- !is_wind

  gen_mw <- matrix(0.0, nrow = n_hours, ncol = n_sites)
  capacities_mw <- numeric(n_sites)
  total_clipped_mwh <- 0.0
  mean_k <- NULL
  mean_c <- NULL
  mean_eta <- NULL

  idx_s <- which(is_solar)
  if (length(idx_s) > 0L) {
    res_s <- solar_physics_vec(
      doy            = as.numeric(data$doy[, idx_s]),
      hour_utc       = as.numeric(data$hour_utc[, idx_s]),
      lat_deg        = data$lat[idx_s],
      lon_deg        = data$lon[idx_s],
      elev_m         = data$elev[idx_s],
      ghi            = as.numeric(data$ghi[, idx_s]),
      temp_air_c     = as.numeric(data$temp[, idx_s]),
      wind_speed_m_s = as.numeric(data$ws[, idx_s]),
      capacity_mw    = data$cap_mw[idx_s],
      tilt_deg       = data$tilt[idx_s],
      azimuth_deg    = data$azimuth[idx_s],
      model          = "erbs",
      need_details   = FALSE
    )
    p_ac_mat <- res_s$p_ac_kw * 1e-3
    dim(p_ac_mat) <- c(n_hours, length(idx_s))
    gen_mw[, idx_s] <- p_ac_mat
    capacities_mw[idx_s] <- data$cap_mw[idx_s]
    total_clipped_mwh <- sum(res_s$clipped_kw) * 1e-3
    rm(res_s, p_ac_mat)
  }

  idx_w <- which(is_wind)
  if (length(idx_w) > 0L) {
    spline_fn <- build_turbine_spline()
    spacing <- 7.0 * TURBINE_ROTOR_D_M
    coords_4 <- matrix(c(0.0, spacing, 0.0, spacing, 0.0, 0.0, spacing, spacing), nrow = 4L, ncol = 2L)
    shear_mult <- (TURBINE_HUB_H_M / ANEMOMETER_HEIGHT_M)^SHEAR_ALPHA
    hub_w_mat <- data$ws[, idx_w, drop = FALSE] * shear_mult

    wb_fit <- fit_weibull_mle_matrix_nr(hub_w_mat)
    mean_k <- mean(wb_fit$k)
    mean_c <- mean(wb_fit$c)

    press_w <- rep(standard_pressure_pa(data$elev[idx_w]), each = n_hours)
    rho_w <- press_w / (DRY_AIR_GAS_CONSTANT * (as.numeric(data$temp[, idx_w]) + 273.15))
    farm_w <- evaluate_farm_wake_vec(
      coords = coords_4,
      v_hub = as.numeric(hub_w_mat),
      wind_dir_deg = as.numeric(data$wd[, idx_w]),
      air_density = rho_w,
      spline_fn = spline_fn,
      return_deficits = FALSE
    )

    net_mat <- farm_w$net_kw * 1e-3
    dim(net_mat) <- c(n_hours, length(idx_w))
    gen_mw[, idx_w] <- net_mat
    capacities_mw[idx_w] <- 4.0 * TURBINE_RATED_KW * 1e-3

    gross_mat <- farm_w$gross_kw
    dim(gross_mat) <- c(n_hours, length(idx_w))
    net_kw_mat <- farm_w$net_kw
    dim(net_kw_mat) <- c(n_hours, length(idx_w))
    gross_per_site <- colSums(gross_mat)
    net_per_site <- colSums(net_kw_mat)
    etas <- ifelse(gross_per_site > 0.0, pmin(pmax(net_per_site / gross_per_site, 0.0), 1.0), 1.0)
    mean_eta <- mean(etas)
    rm(hub_w_mat, press_w, rho_w, farm_w, net_mat, gross_mat, net_kw_mat)
  }

  lmp <- data$lmp
  total_cap_mw <- sum(capacities_mw)
  total_gen_mwh <- sum(gen_mw)
  total_rev_usd <- sum(gen_mw * lmp)
  fleet_cf <- total_gen_mwh / (total_cap_mw * as.numeric(n_hours))
  fleet_baseload <- mean(lmp)
  fleet_capture <- total_rev_usd / total_gen_mwh
  fleet_vf <- if (abs(fleet_baseload) > 1e-15) (fleet_capture / fleet_baseload) else NULL

  port_risk <- circular_block_bootstrap_portfolio(
    gen_mw, lmp, capacities_mw,
    horizon_years = horizon,
    hours_per_year = min(n_hours, 8760L),
    block_len_hours = min(block_hours, n_hours),
    n_reps = reps,
    seed = seed,
    compute_site_cf = FALSE
  )

  list(
    num_sites = as.integer(n_sites),
    total_site_hours = as.integer(n_sites * n_hours),
    solar_sites = as.integer(length(idx_s)),
    wind_sites = as.integer(length(idx_w)),
    total_capacity_mw = total_cap_mw,
    total_generation_mwh = total_gen_mwh,
    fleet_capacity_factor = fleet_cf,
    fleet_baseload_price_usd_mwh = fleet_baseload,
    fleet_capture_price_usd_mwh = fleet_capture,
    fleet_value_factor = fleet_vf,
    mean_weibull_k = mean_k,
    mean_weibull_c = mean_c,
    mean_wake_array_efficiency = mean_eta,
    total_clipped_mwh = total_clipped_mwh,
    portfolio_npv_mean_usd = port_risk$portfolio_npv_risk$mean,
    portfolio_npv_std_usd = port_risk$portfolio_npv_risk$std_dev,
    portfolio_npv_p50_usd = port_risk$portfolio_npv_risk$p50,
    portfolio_npv_p90_usd = port_risk$portfolio_npv_risk$p90,
    portfolio_npv_p99_usd = port_risk$portfolio_npv_risk$p99,
    portfolio_cvar_p90_usd = port_risk$portfolio_npv_risk$cvar_p90,
    portfolio_annual_revenue_p50_usd = port_risk$portfolio_annual_revenue_risk$p50,
    portfolio_annual_revenue_p90_usd = port_risk$portfolio_annual_revenue_risk$p90,
    sum_standalone_p90_npv_usd = port_risk$sum_standalone_p90_npv_usd,
    diversification_benefit_p90_usd = port_risk$diversification_benefit_p90_usd,
    portfolio_p90_to_p50_ratio = port_risk$portfolio_p90_to_p50_ratio
  )
}

# ---------------------------------------------------------------------------
# Main benchmark driver
# ---------------------------------------------------------------------------
main <- function() {
  t_script_start <- proc.time()[["elapsed"]]
  if (file.exists("benchmarks/data/parity.csv")) {
    bench_prefix <- "benchmarks/"
  } else if (file.exists("data/parity.csv")) {
    bench_prefix <- ""
  } else {
    stop("Missing benchmarks/data/parity.csv (checked repo root and benchmarks/)")
  }
  parity_path <- paste0(bench_prefix, "data/parity.csv")
  scale_path  <- paste0(bench_prefix, "data/scale.csv")
  out_path    <- paste0(bench_prefix, "r_results.json")

  parity_reps <- 1000L
  scale_reps  <- 500L
  horizon     <- 30L
  block_hours <- 168L
  seed        <- 20260101L
  max_runs    <- 3L

  if (!file.exists(parity_path)) stop("Missing parity dataset: ", parity_path)
  if (!file.exists(scale_path))  stop("Missing scale dataset: ", scale_path)

  # 1. Single parity run on benchmarks/data/parity.csv
  parity_res <- run_parity_oracle(
    parity_path, input_label = "benchmarks/data/parity.csv",
    reps = parity_reps, horizon = horizon, block_hours = block_hours, seed = seed
  )

  # 2. Timed iterations on benchmarks/data/scale.csv (3 runs, or fewer if slow; total runtime <60s)
  e2e_runs_ms <- numeric(0)
  comp_runs_ms <- numeric(0)
  scale_metrics <- NULL
  scale_n <- 0L

  for (r in seq_len(max_runs)) {
    if (r > 1L) {
      elapsed_total_ms <- (proc.time()[["elapsed"]] - t_script_start) * 1000.0
      max_run_ms <- max(e2e_runs_ms)
      if (max_run_ms > 15000.0 || (elapsed_total_ms + max_run_ms) > 55000.0) {
        break
      }
    }
    t_load0 <- proc.time()[["elapsed"]]
    data_s <- load_hourly_csv_columnar(scale_path)
    t_comp0 <- proc.time()[["elapsed"]]
    scale_metrics <- compute_scale_fleet(
      data_s, reps = scale_reps, horizon = horizon, block_hours = block_hours, seed = seed
    )
    t_end <- proc.time()[["elapsed"]]
    scale_n <- data_s$n_rows
    e2e_runs_ms <- c(e2e_runs_ms, (t_end - t_load0) * 1000.0)
    comp_runs_ms <- c(comp_runs_ms, (t_end - t_comp0) * 1000.0)
    rm(data_s)
    invisible(gc(FALSE))
  }

  scale_ms_median <- stats::median(e2e_runs_ms)
  scale_comp_ms_median <- stats::median(comp_runs_ms)

  scale_metrics$input <- "benchmarks/data/scale.csv"
  scale_metrics$runs <- as.integer(length(e2e_runs_ms))
  scale_metrics$n_replications <- as.integer(scale_reps)
  scale_metrics$horizon_years <- as.integer(horizon)
  scale_metrics$median_e2e_ms <- scale_ms_median
  scale_metrics$min_e2e_ms <- min(e2e_runs_ms)
  scale_metrics$median_compute_ms <- scale_comp_ms_median
  scale_metrics$min_compute_ms <- min(comp_runs_ms)
  scale_metrics$warm_e2e_runs_ms <- I(e2e_runs_ms)
  scale_metrics$warm_compute_runs_ms <- I(comp_runs_ms)

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_res$metrics,
    parity_ms = parity_res$elapsed_ms,
    scale_ms_median = scale_ms_median,
    scale_runs_ms = I(e2e_runs_ms),
    scale_compute_ms_median = scale_comp_ms_median,
    scale_compute_runs_ms = I(comp_runs_ms),
    scale_n = as.integer(scale_n),
    scale_metrics = scale_metrics
  )

  dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
  writeLines(to_json(payload), con = out_path, useBytes = TRUE)

  cat(sprintf(
    "{\"output\": \"%s\", \"r_version\": \"%s\", \"parity_ms\": %.2f, \"scale_ms_median\": %.2f, \"scale_compute_ms_median\": %.2f, \"scale_runs\": %d, \"scale_n\": %d}\n",
    out_path, R.version.string, parity_res$elapsed_ms, scale_ms_median, scale_comp_ms_median, length(e2e_runs_ms), scale_n
  ))
}

main()
