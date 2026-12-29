# Zero-extra-crate R wrapper for the pure-Rust `windsolar` CLI engine.
#
# Marshals R data.frames / data.tables to temporary CSV files via
# `data.table::fwrite()` (with base `utils::write.csv()` fallback if
# `data.table` is absent), executes the compiled `windsolar` binary
# (crate `windsolar-cli`), parses RFC 8259 JSON with zero required CRAN
# JSON dependencies (uses `jsonlite` when available, otherwise an exact
# built-in base-R recursive-descent parser), and returns tidy R lists and
# data.frames.
#
# Quick start:
#   source("wrappers/r/windsolar.R")
#   res <- windsolar_estimate("benchmarks/data/parity.csv", reps = 500L)
#   print(res)
#   res$summary
#   res$sites

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.ws_detect_script_dir <- function() {
  # 1. Rscript --file=<path>
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    p <- sub("^--file=", "", file_flag[1L])
    if (nzchar(p)) return(dirname(normalizePath(p, mustWork = FALSE)))
  }
  # 2. source(".../windsolar.R")
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
    if (!is.null(ofile) && is.character(ofile) && nzchar(ofile)) {
      return(dirname(normalizePath(ofile, mustWork = FALSE)))
    }
  }
  NULL
}

.ws_script_dir <- .ws_detect_script_dir()

windsolar_find_binary <- function(binary = NULL) {
  exe_names <- if (.Platform$OS.type == "windows") {
    c("windsolar.exe", "windsolar-cli.exe")
  } else {
    c("windsolar", "windsolar-cli")
  }

  if (!is.null(binary)) {
    cand <- path.expand(as.character(binary)[1L])
    if (file.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
    stop(sprintf("Explicit windsolar binary not found: %s", cand), call. = FALSE)
  }

  env_bin <- Sys.getenv("WINDSOLAR_BIN", unset = "")
  if (nzchar(env_bin)) {
    cand <- path.expand(env_bin)
    if (file.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
    stop(sprintf("WINDSOLAR_BIN points to missing file: %s", cand), call. = FALSE)
  }

  candidates <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(cargo_target, prof, nm))
      }
    }
  }

  roots <- c(
    getwd(),
    dirname(getwd()),
    dirname(dirname(getwd()))
  )
  if (!is.null(.ws_script_dir) && nzchar(.ws_script_dir)) {
    roots <- c(dirname(dirname(.ws_script_dir)), roots)
  }
  roots <- unique(roots)
  for (root in roots) {
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(root, "target", prof, nm))
      }
    }
  }

  for (cand in candidates) {
    if (file.exists(cand) && !dir.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  for (nm in c("windsolar", "windsolar-cli")) {
    found <- Sys.which(nm)
    if (nzchar(found)) {
      return(normalizePath(unname(found), mustWork = TRUE))
    }
  }

  stop(
    "Could not locate the compiled `windsolar` binary. ",
    "Build it with `cargo build --release` or set WINDSOLAR_BIN=/path/to/windsolar.",
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Zero-dependency RFC 8259 JSON parser (pure base R; uses jsonlite if present)
# ---------------------------------------------------------------------------

.ws_parse_json_base <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  pos <- 1L

  skip_ws <- function() {
    while (pos <= n && chars[pos] %in% c(" ", "\t", "\r", "\n")) {
      pos <<- pos + 1L
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L # consume opening quote
    buf <- character(0L)
    start <- pos
    while (pos <= n) {
      ch <- chars[pos]
      if (ch == "\"") {
        if (pos > start) {
          buf <- c(buf, paste(chars[start:(pos - 1L)], collapse = ""))
        }
        pos <<- pos + 1L
        return(paste(buf, collapse = ""))
      }
      if (ch == "\\") {
        if (pos > start) {
          buf <- c(buf, paste(chars[start:(pos - 1L)], collapse = ""))
        }
        pos <<- pos + 1L
        if (pos > n) stop("Unterminated escape in JSON string", call. = FALSE)
        esc <- chars[pos]
        if (esc == "\"") {
          buf <- c(buf, "\"")
        } else if (esc == "\\") {
          buf <- c(buf, "\\")
        } else if (esc == "/") {
          buf <- c(buf, "/")
        } else if (esc == "b") {
          buf <- c(buf, "\b")
        } else if (esc == "f") {
          buf <- c(buf, "\f")
        } else if (esc == "n") {
          buf <- c(buf, "\n")
        } else if (esc == "r") {
          buf <- c(buf, "\r")
        } else if (esc == "t") {
          buf <- c(buf, "\t")
        } else if (esc == "u") {
          if (pos + 4L > n) stop("Truncated \\u escape in JSON string", call. = FALSE)
          hex <- paste(chars[(pos + 1L):(pos + 4L)], collapse = "")
          buf <- c(buf, intToUtf8(strtoi(hex, 16L)))
          pos <<- pos + 4L
        } else {
          stop(sprintf("Invalid JSON escape \\%s", esc), call. = FALSE)
        }
        pos <<- pos + 1L
        start <- pos
      } else {
        pos <<- pos + 1L
      }
    }
    stop("Unterminated JSON string", call. = FALSE)
  }

  num_chars <- c("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "e", "E", ".", "+", "-")

  parse_number <- function() {
    start <- pos
    while (pos <= n && chars[pos] %in% num_chars) {
      pos <<- pos + 1L
    }
    tok <- paste(chars[start:(pos - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(tok))
    if (is.na(val)) {
      stop(sprintf("Invalid JSON number: %s", tok), call. = FALSE)
    }
    val
  }

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    skip_ws()
    out <- list()
    if (pos <= n && chars[pos] == "]") {
      pos <<- pos + 1L
      return(out)
    }
    idx <- 1L
    repeat {
      skip_ws()
      out[[idx]] <- parse_value()
      idx <- idx + 1L
      skip_ws()
      if (pos > n) stop("Unterminated JSON array", call. = FALSE)
      if (chars[pos] == "]") {
        pos <<- pos + 1L
        return(out)
      }
      if (chars[pos] != ",") {
        stop(sprintf("Expected ',' or ']' in JSON array at pos %d", pos), call. = FALSE)
      }
      pos <<- pos + 1L
    }
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    skip_ws()
    keys <- character(0L)
    vals <- list()
    if (pos <= n && chars[pos] == "}") {
      pos <<- pos + 1L
      return(structure(list(), names = character(0L)))
    }
    idx <- 1L
    repeat {
      skip_ws()
      if (pos > n || chars[pos] != "\"") {
        stop(sprintf("Expected string key in JSON object at pos %d", pos), call. = FALSE)
      }
      k <- parse_string()
      skip_ws()
      if (pos > n || chars[pos] != ":") {
        stop(sprintf("Expected ':' after JSON key '%s'", k), call. = FALSE)
      }
      pos <<- pos + 1L
      skip_ws()
      v <- parse_value()
      keys[idx] <- k
      vals[[idx]] <- v
      idx <- idx + 1L
      skip_ws()
      if (pos > n) stop("Unterminated JSON object", call. = FALSE)
      if (chars[pos] == "}") {
        pos <<- pos + 1L
        names(vals) <- keys
        return(vals)
      }
      if (chars[pos] != ",") {
        stop(sprintf("Expected ',' or '}' in JSON object at pos %d", pos), call. = FALSE)
      }
      pos <<- pos + 1L
    }
  }

  parse_value <- function() {
    skip_ws()
    if (pos > n) stop("Unexpected end of JSON input", call. = FALSE)
    ch <- chars[pos]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t" && pos + 3L <= n && paste(chars[pos:(pos + 3L)], collapse = "") == "true") {
      pos <<- pos + 4L
      return(TRUE)
    }
    if (ch == "f" && pos + 4L <= n && paste(chars[pos:(pos + 4L)], collapse = "") == "false") {
      pos <<- pos + 5L
      return(FALSE)
    }
    if (ch == "n" && pos + 3L <= n && paste(chars[pos:(pos + 3L)], collapse = "") == "null") {
      pos <<- pos + 4L
      return(NULL)
    }
    parse_number()
  }

  res <- parse_value()
  skip_ws()
  if (pos <= n) {
    stop(sprintf("Trailing characters in JSON output at pos %d", pos), call. = FALSE)
  }
  res
}

.ws_parse_json <- function(text) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(text, simplifyVector = FALSE))
  }
  .ws_parse_json_base(text)
}

# ---------------------------------------------------------------------------
# Subprocess invocation & CSV marshaling helpers
# ---------------------------------------------------------------------------

.ws_run_cli <- function(args, binary = NULL) {
  bin <- windsolar_find_binary(binary)
  out_file <- tempfile(pattern = "windsolar_out_", fileext = ".json")
  err_file <- tempfile(pattern = "windsolar_err_", fileext = ".log")
  on.exit(unlink(c(out_file, err_file), force = TRUE), add = TRUE)

  status <- system2(bin, args = args, stdout = out_file, stderr = err_file)
  if (!identical(as.integer(status), 0L)) {
    err_txt <- if (file.exists(err_file)) {
      paste(readLines(err_file, warn = FALSE), collapse = "\n")
    } else {
      ""
    }
    stop(
      sprintf("windsolar CLI failed (rc=%d): %s", as.integer(status), trimws(err_txt)),
      call. = FALSE
    )
  }

  raw_json <- paste(readLines(out_file, warn = FALSE), collapse = "\n")
  if (!nzchar(trimws(raw_json))) {
    stop("windsolar CLI returned empty JSON output", call. = FALSE)
  }
  .ws_parse_json(raw_json)
}

.ws_write_csv <- function(df, path) {
  df <- as.data.frame(df, stringsAsFactors = FALSE)
  for (int_col in intersect(c("year", "day_of_year", "doy"), names(df))) {
    df[[int_col]] <- as.integer(round(as.numeric(df[[int_col]])))
  }
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = path, na = "")
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, na = "")
  }
}

.ws_num <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.ws_int <- function(x) {
  if (is.null(x)) NA_integer_ else as.integer(x)
}

.ws_build_estimate_result <- function(parsed) {
  if (identical(parsed$mode, "eia923_renewables")) {
    monthly_vals <- vapply(parsed$monthly_generation_mwh, .ws_num, numeric(1L))
    summary_df <- data.frame(
      mode = "eia923_renewables",
      num_plants = .ws_int(parsed$num_plants),
      solar_plants = .ws_int(parsed$solar_plants),
      wind_plants = .ws_int(parsed$wind_plants),
      total_solar_generation_mwh = .ws_num(parsed$total_solar_generation_mwh),
      total_wind_generation_mwh = .ws_num(parsed$total_wind_generation_mwh),
      total_generation_mwh = .ws_num(parsed$total_generation_mwh),
      annual_gen_weibull_k = .ws_num(parsed$annual_gen_weibull_k),
      annual_gen_weibull_c = .ws_num(parsed$annual_gen_weibull_c),
      annual_gen_weibull_se_k = .ws_num(parsed$annual_gen_weibull_se_k),
      annual_gen_weibull_se_c = .ws_num(parsed$annual_gen_weibull_se_c),
      elapsed_ms = .ws_num(parsed$elapsed_ms),
      stringsAsFactors = FALSE
    )
    monthly_df <- data.frame(
      month = seq_along(monthly_vals),
      generation_mwh = monthly_vals,
      stringsAsFactors = FALSE
    )
    return(structure(
      list(summary = summary_df, monthly = monthly_df, raw = parsed),
      class = "windsolar_eia923"
    ))
  }

  summary_df <- data.frame(
    command = as.character(parsed$command),
    num_sites = .ws_int(parsed$num_sites),
    total_site_hours = .ws_int(parsed$total_site_hours),
    solar_sites = .ws_int(parsed$solar_sites),
    wind_sites = .ws_int(parsed$wind_sites),
    total_capacity_mw = .ws_num(parsed$total_capacity_mw),
    total_generation_mwh = .ws_num(parsed$total_generation_mwh),
    fleet_capacity_factor = .ws_num(parsed$fleet_capacity_factor),
    fleet_baseload_price_usd_mwh = .ws_num(parsed$fleet_baseload_price_usd_mwh),
    fleet_capture_price_usd_mwh = .ws_num(parsed$fleet_capture_price_usd_mwh),
    fleet_value_factor = .ws_num(parsed$fleet_value_factor),
    mean_weibull_k = .ws_num(parsed$mean_weibull_k),
    mean_weibull_c = .ws_num(parsed$mean_weibull_c),
    mean_wake_array_efficiency = .ws_num(parsed$mean_wake_array_efficiency),
    total_clipped_mwh = .ws_num(parsed$total_clipped_mwh),
    portfolio_npv_mean_usd = .ws_num(parsed$portfolio_npv_mean_usd),
    portfolio_npv_std_usd = .ws_num(parsed$portfolio_npv_std_usd),
    portfolio_npv_p50_usd = .ws_num(parsed$portfolio_npv_p50_usd),
    portfolio_npv_p90_usd = .ws_num(parsed$portfolio_npv_p90_usd),
    portfolio_npv_p99_usd = .ws_num(parsed$portfolio_npv_p99_usd),
    portfolio_cvar_p90_usd = .ws_num(parsed$portfolio_cvar_p90_usd),
    portfolio_annual_revenue_p50_usd = .ws_num(parsed$portfolio_annual_revenue_p50_usd),
    portfolio_annual_revenue_p90_usd = .ws_num(parsed$portfolio_annual_revenue_p90_usd),
    sum_standalone_p90_npv_usd = .ws_num(parsed$sum_standalone_p90_npv_usd),
    diversification_benefit_p90_usd = .ws_num(parsed$diversification_benefit_p90_usd),
    portfolio_p90_to_p50_ratio = .ws_num(parsed$portfolio_p90_to_p50_ratio),
    elapsed_ms = .ws_num(parsed$elapsed_ms),
    stringsAsFactors = FALSE
  )

  sites_list <- parsed$sites
  if (!is.null(sites_list) && length(sites_list) > 0L) {
    sites_df <- data.frame(
      site_id = vapply(sites_list, function(s) as.character(s$site_id), character(1L)),
      capacity_mw = vapply(sites_list, function(s) .ws_num(s$capacity_mw), numeric(1L)),
      capacity_factor = vapply(sites_list, function(s) .ws_num(s$capacity_factor), numeric(1L)),
      baseload_price_usd_mwh = vapply(sites_list, function(s) .ws_num(s$baseload_price_usd_mwh), numeric(1L)),
      capture_price_usd_mwh = vapply(sites_list, function(s) .ws_num(s$capture_price_usd_mwh), numeric(1L)),
      value_factor = vapply(sites_list, function(s) .ws_num(s$value_factor), numeric(1L)),
      mean_array_efficiency = vapply(sites_list, function(s) .ws_num(s$mean_array_efficiency), numeric(1L)),
      total_clipped_mwh = vapply(sites_list, function(s) .ws_num(s$total_clipped_mwh), numeric(1L)),
      weibull_k = vapply(sites_list, function(s) .ws_num(s$weibull_k), numeric(1L)),
      weibull_c = vapply(sites_list, function(s) .ws_num(s$weibull_c), numeric(1L)),
      weibull_se_k = vapply(sites_list, function(s) .ws_num(s$weibull_se_k), numeric(1L)),
      weibull_se_c = vapply(sites_list, function(s) .ws_num(s$weibull_se_c), numeric(1L)),
      weibull_log_likelihood = vapply(sites_list, function(s) .ws_num(s$weibull_log_likelihood), numeric(1L)),
      npv_p50_usd = vapply(sites_list, function(s) .ws_num(s$npv_p50_usd), numeric(1L)),
      npv_p90_usd = vapply(sites_list, function(s) .ws_num(s$npv_p90_usd), numeric(1L)),
      npv_p99_usd = vapply(sites_list, function(s) .ws_num(s$npv_p99_usd), numeric(1L)),
      p90_to_p50_ratio = vapply(sites_list, function(s) .ws_num(s$p90_to_p50_ratio), numeric(1L)),
      stringsAsFactors = FALSE
    )
  } else {
    sites_df <- data.frame(
      site_id = character(0L),
      capacity_mw = numeric(0L),
      capacity_factor = numeric(0L),
      baseload_price_usd_mwh = numeric(0L),
      capture_price_usd_mwh = numeric(0L),
      value_factor = numeric(0L),
      mean_array_efficiency = numeric(0L),
      total_clipped_mwh = numeric(0L),
      weibull_k = numeric(0L),
      weibull_c = numeric(0L),
      weibull_se_k = numeric(0L),
      weibull_se_c = numeric(0L),
      weibull_log_likelihood = numeric(0L),
      npv_p50_usd = numeric(0L),
      npv_p90_usd = numeric(0L),
      npv_p99_usd = numeric(0L),
      p90_to_p50_ratio = numeric(0L),
      stringsAsFactors = FALSE
    )
  }

  npv_q <- c(
    p50 = summary_df$portfolio_npv_p50_usd,
    p90 = summary_df$portfolio_npv_p90_usd,
    p99 = summary_df$portfolio_npv_p99_usd
  )

  structure(
    list(
      summary = summary_df,
      sites = sites_df,
      npv_quantiles = npv_q,
      raw = parsed
    ),
    class = "windsolar_estimate"
  )
}

# ---------------------------------------------------------------------------
# Public R Wrapper Functions
# ---------------------------------------------------------------------------

#' Run full renewable physics, Weibull MLE, wake loss & 30-yr P50/P90/P99 risk.
#'
#' @param data A `data.frame` / `data.table` of hourly site records OR a path
#'   to an existing CSV file (hourly panel or EIA Form 923).
#' @param reps Number of Circular Block Bootstrap replications (default 500L).
#' @param horizon Revenue NPV horizon in years (default 30L).
#' @param block_hours Block length in hours (default 168L).
#' @param seed Deterministic RNG seed (default 20260101L).
#' @param model Solar decomposition model: `"erbs"` or `"disc"`.
#' @param tech Site technology policy: `"auto"`, `"solar"`, `"wind"`, or `"mixed"`.
#' @param calm_threshold Calm wind censoring threshold in m/s (default 0.0).
#' @param threads Optional worker thread count (`>= 1L`).
#' @param binary Optional explicit path to the compiled `windsolar` binary.
#' @return A tidy S3 list (`windsolar_estimate` or `windsolar_eia923`) with
#'   `$summary` (`data.frame`), `$sites` (`data.frame`), `$npv_quantiles`, and `$raw`.
windsolar_estimate <- function(
  data,
  reps = 500L,
  horizon = 30L,
  block_hours = 168L,
  seed = 20260101L,
  model = c("erbs", "disc"),
  tech = c("auto", "solar", "wind", "mixed"),
  calm_threshold = 0.0,
  threads = NULL,
  binary = NULL
) {
  model <- match.arg(model)
  tech <- match.arg(tech)

  tmp_csv <- NULL
  if (is.character(data) && length(data) == 1L) {
    if (!file.exists(data)) {
      stop(sprintf("Input CSV not found: %s", data), call. = FALSE)
    }
    input_path <- normalizePath(data, mustWork = TRUE)
  } else if (is.data.frame(data)) {
    tmp_csv <- tempfile(pattern = "windsolar_in_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    .ws_write_csv(data, tmp_csv)
    input_path <- tmp_csv
  } else {
    stop("`data` must be a data.frame/data.table or a single CSV file path.", call. = FALSE)
  }

  args <- c(
    "estimate",
    "--input", shQuote(input_path),
    "--reps", as.character(as.integer(reps)),
    "--horizon", as.character(as.integer(horizon)),
    "--block-hours", as.character(as.integer(block_hours)),
    "--seed", sprintf("%.0f", as.numeric(seed)),
    "--model", model,
    "--tech", tech,
    "--calm-threshold", sprintf("%.17g", as.numeric(calm_threshold))
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }

  parsed <- .ws_run_cli(args, binary = binary)
  .ws_build_estimate_result(parsed)
}

#' Fit 2-parameter Weibull wind-speed MLE via safeguarded Newton-Raphson.
#'
#' @param wind_speed Numeric vector of wind speeds, a `data.frame`, or CSV path.
#' @param col Column name when passing a `data.frame` or CSV path.
#' @param calm_threshold Optional calm censoring threshold in m/s (`NULL` rejects <= 0).
#' @param binary Optional explicit path to the compiled `windsolar` binary.
#' @return A tidy S3 list (`windsolar_weibull`) with `$summary` (`data.frame`),
#'   `$coef`, `$se`, and `$raw`.
windsolar_weibull_mle <- function(
  wind_speed,
  col = "wind_speed_m_s",
  calm_threshold = NULL,
  binary = NULL
) {
  tmp_csv <- NULL
  if (is.character(wind_speed) && length(wind_speed) == 1L) {
    if (!file.exists(wind_speed)) {
      stop(sprintf("Input CSV not found: %s", wind_speed), call. = FALSE)
    }
    input_path <- normalizePath(wind_speed, mustWork = TRUE)
  } else if (is.data.frame(wind_speed)) {
    tmp_csv <- tempfile(pattern = "windsolar_wb_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    .ws_write_csv(wind_speed, tmp_csv)
    input_path <- tmp_csv
  } else if (is.numeric(wind_speed)) {
    tmp_csv <- tempfile(pattern = "windsolar_wb_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    df <- stats::setNames(data.frame(as.numeric(wind_speed)), col)
    .ws_write_csv(df, tmp_csv)
    input_path <- tmp_csv
  } else {
    stop("`wind_speed` must be a numeric vector, data.frame, or CSV path.", call. = FALSE)
  }

  args <- c("weibull-mle", "--input", shQuote(input_path), "--col", shQuote(col))
  if (!is.null(calm_threshold)) {
    args <- c(args, "--calm-threshold", sprintf("%.17g", as.numeric(calm_threshold)))
  }

  parsed <- .ws_run_cli(args, binary = binary)
  summary_df <- data.frame(
    n_valid = .ws_int(parsed$n_valid),
    n_censored_calm = .ws_int(parsed$n_censored_calm),
    shape_k = .ws_num(parsed$shape_k),
    scale_c = .ws_num(parsed$scale_c),
    bias_corrected_k = .ws_num(parsed$bias_corrected_k),
    std_err_k = .ws_num(parsed$std_err_k),
    std_err_c = .ws_num(parsed$std_err_c),
    log_likelihood = .ws_num(parsed$log_likelihood),
    aic = .ws_num(parsed$aic),
    bic = .ws_num(parsed$bic),
    iterations = .ws_int(parsed$iterations),
    score_residual = .ws_num(parsed$score_residual),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      summary = summary_df,
      coef = c(shape_k = summary_df$shape_k, scale_c = summary_df$scale_c),
      se = c(shape_k = summary_df$std_err_k, scale_c = summary_df$std_err_c),
      raw = parsed
    ),
    class = "windsolar_weibull"
  )
}

#' Single-hour solar position, Erbs/DISC decomposition, Hay-Davies POA & PVWatts v5.
windsolar_solar_sim <- function(
  lat = 33.4484,
  lon = -112.0740,
  elev = 331.0,
  doy = 172L,
  hour = 19.5,
  ghi = 920.0,
  temp = 34.0,
  wind = 3.5,
  tilt = 25.0,
  model = c("erbs", "disc"),
  binary = NULL
) {
  model <- match.arg(model)
  args <- c(
    "solar-sim",
    "--lat", sprintf("%.17g", as.numeric(lat)),
    "--lon", sprintf("%.17g", as.numeric(lon)),
    "--elev", sprintf("%.17g", as.numeric(elev)),
    "--doy", as.character(as.integer(doy)),
    "--hour", sprintf("%.17g", as.numeric(hour)),
    "--ghi", sprintf("%.17g", as.numeric(ghi)),
    "--temp", sprintf("%.17g", as.numeric(temp)),
    "--wind", sprintf("%.17g", as.numeric(wind)),
    "--tilt", sprintf("%.17g", as.numeric(tilt)),
    "--model", model
  )
  parsed <- .ws_run_cli(args, binary = binary)
  data.frame(
    zenith_deg = .ws_num(parsed$zenith_deg),
    azimuth_deg = .ws_num(parsed$azimuth_deg),
    air_mass_absolute = .ws_num(parsed$air_mass_absolute),
    dni_w_m2 = .ws_num(parsed$dni_w_m2),
    dhi_w_m2 = .ws_num(parsed$dhi_w_m2),
    poa_global_w_m2 = .ws_num(parsed$poa_global_w_m2),
    cell_temp_c = .ws_num(parsed$cell_temp_c),
    p_dc_kw = .ws_num(parsed$p_dc_kw),
    p_ac_kw = .ws_num(parsed$p_ac_kw),
    clipped_kw = .ws_num(parsed$clipped_kw),
    stringsAsFactors = FALSE
  )
}

#' Evaluate Jensen/Katic wind-farm wake-loss array factor.
windsolar_wake_eval <- function(
  turbines = 16L,
  spacing_d = 7.0,
  speed = 8.5,
  dir = 270.0,
  kw = 0.075,
  binary = NULL
) {
  args <- c(
    "wake-eval",
    "--turbines", as.character(as.integer(turbines)),
    "--spacing-d", sprintf("%.17g", as.numeric(spacing_d)),
    "--speed", sprintf("%.17g", as.numeric(speed)),
    "--dir", sprintf("%.17g", as.numeric(dir)),
    "--kw", sprintf("%.17g", as.numeric(kw))
  )
  parsed <- .ws_run_cli(args, binary = binary)
  data.frame(
    n_turbines = .ws_int(parsed$n_turbines),
    gross_power_kw = .ws_num(parsed$gross_power_kw),
    net_power_kw = .ws_num(parsed$net_power_kw),
    array_efficiency = .ws_num(parsed$array_efficiency),
    wake_loss_frac = .ws_num(parsed$wake_loss_frac),
    stringsAsFactors = FALSE
  )
}

#' Single-site 30-year Circular Block Bootstrap P50/P90/P99 revenue risk.
windsolar_risk_bootstrap <- function(
  data,
  capacity_mw = 100.0,
  reps = 1000L,
  horizon = 30L,
  block_hours = 168L,
  seed = 20260101L,
  threads = NULL,
  binary = NULL
) {
  tmp_csv <- NULL
  if (is.character(data) && length(data) == 1L) {
    if (!file.exists(data)) {
      stop(sprintf("Input CSV not found: %s", data), call. = FALSE)
    }
    input_path <- normalizePath(data, mustWork = TRUE)
  } else if (is.data.frame(data)) {
    df <- as.data.frame(data, stringsAsFactors = FALSE)
    if (!("year" %in% names(df))) df$year <- 2025L
    if (!("elevation_m" %in% names(df)) && !("elevation" %in% names(df))) df$elevation_m <- 0.0
    if (!("wind_dir_deg" %in% names(df)) && !("wind_dir" %in% names(df))) df$wind_dir_deg <- 270.0
    tmp_csv <- tempfile(pattern = "windsolar_risk_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    .ws_write_csv(df, tmp_csv)
    input_path <- tmp_csv
  } else {
    stop("`data` must be a data.frame/data.table or a single CSV file path.", call. = FALSE)
  }

  args <- c(
    "risk-bootstrap",
    "--input", shQuote(input_path),
    "--capacity-mw", sprintf("%.17g", as.numeric(capacity_mw)),
    "--reps", as.character(as.integer(reps)),
    "--horizon", as.character(as.integer(horizon)),
    "--block-hours", as.character(as.integer(block_hours)),
    "--seed", sprintf("%.0f", as.numeric(seed))
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }

  parsed <- .ws_run_cli(args, binary = binary)
  summary_df <- data.frame(
    site_id = as.character(parsed$site_id),
    capacity_factor = .ws_num(parsed$capacity_factor),
    capture_price_usd_mwh = .ws_num(parsed$capture_price_usd_mwh),
    value_factor = .ws_num(parsed$value_factor),
    npv_p50_usd = .ws_num(parsed$npv_p50_usd),
    npv_p90_usd = .ws_num(parsed$npv_p90_usd),
    npv_p99_usd = .ws_num(parsed$npv_p99_usd),
    p90_to_p50_ratio = .ws_num(parsed$p90_to_p50_ratio),
    stringsAsFactors = FALSE
  )
  list(
    summary = summary_df,
    npv_quantiles = c(
      p50 = summary_df$npv_p50_usd,
      p90 = summary_df$npv_p90_usd,
      p99 = summary_df$npv_p99_usd
    ),
    raw = parsed
  )
}

#' Run built-in 4-site hybrid solar/wind portfolio demo in JSON mode.
windsolar_demo <- function(threads = NULL, binary = NULL) {
  args <- c("demo", "--json")
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  parsed <- .ws_run_cli(args, binary = binary)
  .ws_build_estimate_result(parsed)
}

# ---------------------------------------------------------------------------
# S3 print methods
# ---------------------------------------------------------------------------

print.windsolar_estimate <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "windsolar-rs Estimate (%d sites | %d site-hours | %.2f MWac | %.2f ms)\n",
    s$num_sites, s$total_site_hours, s$total_capacity_mw, s$elapsed_ms
  ))
  cat(sprintf(
    "  Fleet CF:       %.4f | Capture Price: $%.2f/MWh | Value Factor: %.4f\n",
    s$fleet_capacity_factor, s$fleet_capture_price_usd_mwh, s$fleet_value_factor
  ))
  cat(sprintf(
    "  30-Yr NPV ($M): P50 = %.2f | P90 = %.2f | P99 = %.2f | P90/P50 = %.4f\n",
    s$portfolio_npv_p50_usd / 1e6,
    s$portfolio_npv_p90_usd / 1e6,
    s$portfolio_npv_p99_usd / 1e6,
    s$portfolio_p90_to_p50_ratio
  ))
  if (nrow(x$sites) > 0L) {
    cat(sprintf("  Per-site table: %d rows in $sites\n", nrow(x$sites)))
  }
  invisible(x)
}

print.windsolar_weibull <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "windsolar-rs Weibull MLE (n = %d, censored = %d, iter = %d)\n",
    s$n_valid, s$n_censored_calm, s$iterations
  ))
  cat(sprintf(
    "  shape_k = %.6f (SE %.6f) | scale_c = %.6f (SE %.6f)\n",
    s$shape_k, s$std_err_k, s$scale_c, s$std_err_c
  ))
  cat(sprintf(
    "  LL = %.4f | AIC = %.4f | BIC = %.4f\n",
    s$log_likelihood, s$aic, s$bic
  ))
  invisible(x)
}

# ---------------------------------------------------------------------------
# Runnable example when executed via `Rscript wrappers/r/windsolar.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  d <- windsolar_demo(threads = 2L)
  print(d)

  set.seed(2026L)
  wb <- windsolar_weibull_mle(stats::rweibull(8760L, shape = 2.15, scale = 7.8))
  print(wb)

  sol <- windsolar_solar_sim(lat = 33.4484, lon = -112.0740, doy = 172L, hour = 19.5, ghi = 920.0)
  print(sol)
}
