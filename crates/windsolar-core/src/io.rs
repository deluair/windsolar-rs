//! Zero-dependency RFC 4180 streaming CSV parser/writer and structured JSON formatter.
//!
//! Designed to parse both synthetic hourly site-weather/price tables and real
//! agency files (NOAA GHCN, EIA Form 860 with title banners, and EIA Form 923
//! with quoted multi-line column headers).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{check_finite, Result, WindsolarError};

/// Options controlling RFC 4180 CSV ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvOptions {
    /// Field delimiter byte (default `b','`).
    pub delimiter: u8,
    /// Quote character byte (default `b'"'`).
    pub quote: u8,
    /// Number of leading metadata/title lines to skip before the header row.
    pub skip_rows: usize,
    /// Whether the first non-skipped row contains column headers.
    pub has_headers: bool,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self {
            delimiter: b',',
            quote: b'"',
            skip_rows: 0,
            has_headers: true,
        }
    }
}

/// Streaming RFC 4180 CSV record reader over any [`BufRead`] source.
///
/// Correctly handles quoted fields, escaped quotes (`""`), CRLF/LF line endings,
/// and embedded newlines inside quoted fields (e.g., EIA Form 923 column headers).
pub struct CsvReader<R: BufRead> {
    reader: R,
    delimiter: char,
    quote: char,
    line_num: usize,
    first_record: bool,
    line_buf: String,
}

impl<R: BufRead> CsvReader<R> {
    /// Creates a new streaming CSV reader from a buffered reader and options.
    #[must_use]
    pub fn new(reader: R, options: CsvOptions) -> Self {
        Self {
            reader,
            delimiter: options.delimiter as char,
            quote: options.quote as char,
            line_num: 0,
            first_record: true,
            line_buf: String::new(),
        }
    }

    /// Returns the 1-based physical line number most recently read.
    #[must_use]
    pub const fn line_number(&self) -> usize {
        self.line_num
    }

    /// Reads the next logical CSV record into `Vec<String>`, returning `Ok(None)` at EOF.
    pub fn next_record(&mut self) -> Result<Option<Vec<String>>> {
        let mut fields: Vec<String> = Vec::new();
        let mut current = String::new();
        let mut in_quotes = false;
        let mut started = false;

        loop {
            self.line_buf.clear();
            let bytes = self.reader.read_line(&mut self.line_buf)?;
            if bytes == 0 {
                if in_quotes {
                    return Err(WindsolarError::ParseError {
                        line: self.line_num,
                        column: Some(fields.len() + 1),
                        message: "unterminated quoted CSV field at EOF".to_string(),
                    });
                }
                if !started {
                    return Ok(None);
                }
                fields.push(current);
                return Ok(Some(fields));
            }
            self.line_num += 1;

            // Strip trailing \r\n or \n for non-quoted record boundaries
            let mut slice = self.line_buf.as_str();
            if self.first_record {
                self.first_record = false;
                if let Some(stripped) = slice.strip_prefix('\u{feff}') {
                    slice = stripped;
                }
            }
            let raw_no_cr = slice.trim_end_matches(['\r', '\n']);

            // Skip completely blank lines outside quotes
            if !started && !in_quotes && raw_no_cr.is_empty() {
                continue;
            }
            started = true;

            let mut chars = raw_no_cr.chars().peekable();
            while let Some(ch) = chars.next() {
                if in_quotes {
                    if ch == self.quote {
                        if chars.peek() == Some(&self.quote) {
                            let _ = chars.next();
                            current.push(self.quote);
                        } else {
                            in_quotes = false;
                        }
                    } else {
                        current.push(ch);
                    }
                } else if ch == self.quote && current.is_empty() {
                    in_quotes = true;
                } else if ch == self.delimiter {
                    fields.push(std::mem::take(&mut current));
                } else {
                    current.push(ch);
                }
            }

            if in_quotes {
                // Embedded newline inside a quoted field: preserve '\n' and continue reading.
                current.push('\n');
            } else {
                fields.push(current);
                return Ok(Some(fields));
            }
        }
    }
}

/// In-memory parsed CSV table with header-name index lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column headers (trimmed/normalized), empty if `has_headers == false`.
    pub headers: Vec<String>,
    /// Map from header string to 0-based column index.
    pub header_index: HashMap<String, usize>,
    /// Data rows, each holding a vector of field strings.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Parses a CSV string using RFC 4180 quoting rules (supporting `""` escapes
    /// and embedded newlines inside quoted fields).
    pub fn from_str_with_options(input: &str, options: CsvOptions) -> Result<Self> {
        let cursor = std::io::Cursor::new(input.as_bytes());
        Self::from_reader(cursor, options)
    }

    /// Reads and parses a CSV table from any [`BufRead`] source.
    pub fn from_reader<R: BufRead>(reader: R, options: CsvOptions) -> Result<Self> {
        let mut csv = CsvReader::new(reader, options);
        for _ in 0..options.skip_rows {
            if csv.next_record()?.is_none() {
                return Ok(Self {
                    headers: Vec::new(),
                    header_index: HashMap::new(),
                    rows: Vec::new(),
                });
            }
        }

        let mut headers = Vec::new();
        let mut header_index = HashMap::new();
        if options.has_headers {
            if let Some(hdr) = csv.next_record()? {
                for (i, raw) in hdr.into_iter().enumerate() {
                    let clean = raw.trim().to_string();
                    header_index.entry(clean.clone()).or_insert(i);
                    let norm = normalize_header(&clean);
                    header_index.entry(norm).or_insert(i);
                    headers.push(clean);
                }
            }
        }

        let mut rows = Vec::new();
        while let Some(rec) = csv.next_record()? {
            rows.push(rec);
        }

        Ok(Self {
            headers,
            header_index,
            rows,
        })
    }

    /// Reads and parses a CSV file from disk.
    pub fn from_file(path: &Path, options: CsvOptions) -> Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::with_capacity(64 * 1024, file);
        Self::from_reader(reader, options)
    }

    /// Looks up the column index for an exact or whitespace-normalized header name.
    pub fn col_index(&self, name: &str) -> Result<usize> {
        if let Some(&idx) = self.header_index.get(name) {
            return Ok(idx);
        }
        let norm = normalize_header(name);
        self.header_index
            .get(&norm)
            .copied()
            .ok_or_else(|| WindsolarError::InvalidInput {
                field: "column",
                reason: format!("missing required CSV column `{name}`"),
            })
    }

    /// Parses a finite `f64` from `(row_idx, col_idx)`.
    pub fn parse_f64(&self, row_idx: usize, col_idx: usize) -> Result<f64> {
        let row = self
            .rows
            .get(row_idx)
            .ok_or_else(|| WindsolarError::InvalidInput {
                field: "row_idx",
                reason: format!("row index {row_idx} out of bounds ({})", self.rows.len()),
            })?;
        let raw = row.get(col_idx).ok_or_else(|| WindsolarError::ParseError {
            line: row_idx + 1,
            column: Some(col_idx + 1),
            message: format!(
                "column index {col_idx} out of bounds (row len {})",
                row.len()
            ),
        })?;
        parse_clean_f64(raw, row_idx + 1, col_idx + 1)
    }

    /// Parses an `i64` from `(row_idx, col_idx)`.
    pub fn parse_i64(&self, row_idx: usize, col_idx: usize) -> Result<i64> {
        let row = self
            .rows
            .get(row_idx)
            .ok_or_else(|| WindsolarError::InvalidInput {
                field: "row_idx",
                reason: format!("row index {row_idx} out of bounds ({})", self.rows.len()),
            })?;
        let raw = row.get(col_idx).ok_or_else(|| WindsolarError::ParseError {
            line: row_idx + 1,
            column: Some(col_idx + 1),
            message: format!(
                "column index {col_idx} out of bounds (row len {})",
                row.len()
            ),
        })?;
        raw.trim()
            .parse::<i64>()
            .map_err(|e| WindsolarError::ParseError {
                line: row_idx + 1,
                column: Some(col_idx + 1),
                message: format!("failed to parse integer `{raw}`: {e}"),
            })
    }
}

/// Normalizes header whitespace (including embedded newlines) and lowercases for matching.
fn normalize_header(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.trim().chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    out
}

fn parse_clean_f64(raw: &str, line: usize, col: usize) -> Result<f64> {
    let trimmed = raw.trim();
    let parsed = if trimmed.contains(',') {
        let stripped: String = trimmed.chars().filter(|&c| c != ',').collect();
        stripped.parse::<f64>()
    } else {
        trimmed.parse::<f64>()
    };
    let val = parsed.map_err(|e| WindsolarError::ParseError {
        line,
        column: Some(col),
        message: format!("failed to parse float `{trimmed}`: {e}"),
    })?;
    check_finite("csv_f64", val)
}

fn parse_eia_opt_f64(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == "-" || trimmed.eq_ignore_ascii_case("na")
    {
        return None;
    }
    let val = if trimmed.contains(',') {
        let stripped: String = trimmed.chars().filter(|&c| c != ',').collect();
        stripped.parse::<f64>().ok()?
    } else {
        trimmed.parse::<f64>().ok()?
    };
    if val.is_finite() {
        Some(val)
    } else {
        None
    }
}

/// Single hourly weather, solar/wind resource, and wholesale LMP observation for a site.
#[derive(Debug, Clone, PartialEq)]
pub struct HourlySiteRecord {
    /// Unique site identifier string (e.g., NOAA station ID or site code).
    pub site_id: String,
    /// Calendar year (e.g., 2024).
    pub year: i32,
    /// Day of year in `1..=366`.
    pub day_of_year: u16,
    /// UTC hour in `[0.0, 24.0)` (e.g., `0.5, 1.5, ..., 23.5` for interval midpoints).
    pub hour_utc: f64,
    /// Site latitude in degrees (`[-90, 90]`, North positive).
    pub latitude_deg: f64,
    /// Site longitude in degrees (`[-180, 180]`, East positive).
    pub longitude_deg: f64,
    /// Site elevation above sea level in meters.
    pub elevation_m: f64,
    /// Global horizontal irradiance ($\text{W}\,\text{m}^{-2}$).
    pub ghi_w_m2: f64,
    /// Ambient dry-bulb air temperature ($^\circ\text{C}$).
    pub temp_air_c: f64,
    /// Reference-height wind speed ($\text{m}\,\text{s}^{-1}$).
    pub wind_speed_m_s: f64,
    /// Meteorological wind direction in degrees clockwise from True North (`[0, 360)`).
    pub wind_dir_deg: f64,
    /// Optional barometric surface pressure in Pascals (if `None`, derived from elevation).
    pub pressure_pa: Option<f64>,
    /// Wholesale locational marginal price ($\text{USD}\,\text{MWh}^{-1}$).
    pub lmp_usd_mwh: f64,
}

/// Structured numeric slice of an EIA Form 923 plant-level wind/solar record.
#[derive(Debug, Clone, PartialEq)]
pub struct Eia923PlantRecord {
    /// EIA Plant Code (`Plant Id`).
    pub plant_id: u32,
    /// Two-letter U.S. state postal abbreviation.
    pub state: String,
    /// Reported prime mover code (`PV`, `WT`, `WS`, etc.).
    pub prime_mover: String,
    /// Reported fuel type code (`SUN`, `WND`).
    pub fuel_type: String,
    /// Twelve monthly net generation observations in MWh (Jan..Dec).
    pub monthly_net_gen_mwh: [f64; 12],
    /// Annual total net generation in MWh.
    pub annual_net_gen_mwh: f64,
}

/// Structured numeric slice of an EIA Form 860 operable wind/solar generator record.
#[derive(Debug, Clone, PartialEq)]
pub struct Eia860GeneratorRecord {
    /// EIA Plant Code.
    pub plant_id: u32,
    /// Generator ID string within the plant.
    pub generator_id: String,
    /// Two-letter U.S. state postal abbreviation.
    pub state: String,
    /// Reported prime mover (`PV`, `WT`, `WS`, etc.).
    pub prime_mover: String,
    /// Nameplate AC capacity in MW.
    pub nameplate_mw: f64,
    /// Operating year (commission year).
    pub operating_year: u16,
}

fn find_col(map: &HashMap<String, usize>, candidates: &[&str]) -> Result<usize> {
    for &c in candidates {
        if let Some(&idx) = map.get(&normalize_header(c)) {
            return Ok(idx);
        }
    }
    Err(WindsolarError::InvalidInput {
        field: "column",
        reason: format!("missing required CSV column (tried {:?})", candidates),
    })
}

fn build_header_map(headers: &[String]) -> HashMap<String, usize> {
    let mut map = HashMap::with_capacity(headers.len() * 2);
    for (i, h) in headers.iter().enumerate() {
        map.entry(normalize_header(h)).or_insert(i);
    }
    map
}

/// Contiguous columnar hourly weather and LMP arrays grouped by site.
///
/// Avoids per-row `String` allocations when streaming millions of site-hours
/// (e.g., 500 sites x 8,760 hours = 4.38M rows).
#[derive(Debug, Clone, PartialEq)]
pub struct HourlySiteColumnar {
    /// Unique site identifier string.
    pub site_id: String,
    /// Optional technology tag (`solar`, `pv`, `wind`, etc.) if present in CSV.
    pub technology: Option<String>,
    /// Optional AC nameplate capacity in MW if present in CSV.
    pub capacity_mw: Option<f64>,
    /// Optional fixed array tilt in degrees if present in CSV.
    pub tilt_deg: Option<f64>,
    /// Optional array azimuth clockwise from True North in degrees if present in CSV.
    pub azimuth_deg: Option<f64>,
    /// Site latitude in degrees.
    pub latitude_deg: f64,
    /// Site longitude in degrees.
    pub longitude_deg: f64,
    /// Site elevation above sea level in meters.
    pub elevation_m: f64,
    /// Optional barometric surface pressure in Pascals.
    pub pressure_pa: Option<f64>,
    /// Calendar year per observation.
    pub year: Vec<i32>,
    /// Day of year (`1..=366`) per observation.
    pub day_of_year: Vec<u16>,
    /// Fractional UTC hour (`[0, 24)`) per observation.
    pub hour_utc: Vec<f64>,
    /// Global horizontal irradiance ($\text{W}\,\text{m}^{-2}$).
    pub ghi_w_m2: Vec<f64>,
    /// Ambient dry-bulb air temperature ($^\circ\text{C}$).
    pub temp_air_c: Vec<f64>,
    /// Reference-height wind speed ($\text{m}\,\text{s}^{-1}$).
    pub wind_speed_m_s: Vec<f64>,
    /// Meteorological wind direction in degrees clockwise from North.
    pub wind_dir_deg: Vec<f64>,
    /// Wholesale locational marginal price ($\text{USD}\,\text{MWh}^{-1}$).
    pub lmp_usd_mwh: Vec<f64>,
}

/// Splits a simple unquoted CSV line into byte-slice ranges without heap allocations per field.
#[inline]
fn split_unquoted_ranges(line: &str, ranges: &mut Vec<(usize, usize)>) {
    ranges.clear();
    let bytes = line.as_bytes();
    let mut start = 0_usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b',' {
            ranges.push((start, i));
            start = i + 1;
        }
    }
    ranges.push((start, bytes.len()));
}

#[inline]
fn split_unquoted_byte_ranges(bytes: &[u8], ranges: &mut Vec<(usize, usize)>) {
    ranges.clear();
    let mut start = 0_usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b',' {
            ranges.push((start, i));
            start = i + 1;
        }
    }
    ranges.push((start, bytes.len()));
}

#[inline]
fn trim_ascii_bytes(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if first.is_ascii_whitespace() {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = b.last() {
        if last.is_ascii_whitespace() {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

/// Bit-exact Clinger-theorem fast path for simple ASCII decimal floats:
/// when `mantissa < 2^53` and `0 <= frac_digits <= 22`, both operands of
/// `(mantissa as f64) / POW10[frac_digits]` are exact in binary64, so IEEE-754
/// division yields the exact same correctly-rounded value as `str::parse::<f64>()`.
#[inline]
fn parse_fast_f64_bytes(raw: &[u8]) -> Option<f64> {
    const POW10: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    const MAX_EXACT_MANTISSA: u64 = (1_u64 << 53) - 1;

    let b = trim_ascii_bytes(raw);
    if b.is_empty() {
        return None;
    }
    let (neg, digits) = match b[0] {
        b'-' => (true, &b[1..]),
        b'+' => (false, &b[1..]),
        _ => (false, b),
    };
    if digits.is_empty() {
        return None;
    }
    let mut mantissa = 0_u64;
    let mut frac_digits = 0_usize;
    let mut seen_dot = false;
    let mut n_digits = 0_usize;

    for &ch in digits {
        if ch.is_ascii_digit() {
            let d = u64::from(ch - b'0');
            if mantissa > (MAX_EXACT_MANTISSA - d) / 10 {
                return None;
            }
            mantissa = mantissa * 10 + d;
            n_digits += 1;
            if seen_dot {
                frac_digits += 1;
            }
        } else if ch == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            return None;
        }
    }
    if n_digits == 0 || frac_digits >= POW10.len() {
        return None;
    }
    let mag = if frac_digits == 0 {
        mantissa as f64
    } else {
        (mantissa as f64) / POW10[frac_digits]
    };
    Some(if neg { -mag } else { mag })
}

#[inline]
fn parse_clean_f64_bytes(raw: &[u8], line: usize, col: usize) -> Result<f64> {
    if let Some(val) = parse_fast_f64_bytes(raw) {
        return check_finite("csv_f64", val);
    }
    let s = std::str::from_utf8(raw).map_err(|e| WindsolarError::ParseError {
        line,
        column: Some(col),
        message: format!("invalid UTF-8 in CSV field: {e}"),
    })?;
    parse_clean_f64(s, line, col)
}

#[inline]
fn parse_opt_f64_bytes(raw: &[u8]) -> Option<f64> {
    let trimmed = trim_ascii_bytes(raw);
    if trimmed.is_empty() || trimmed == b"." || trimmed == b"-" {
        return None;
    }
    if let Some(val) = parse_fast_f64_bytes(trimmed) {
        return if val.is_finite() { Some(val) } else { None };
    }
    std::str::from_utf8(trimmed)
        .ok()
        .and_then(parse_eia_opt_f64)
}

#[inline]
fn parse_u16_bytes(raw: &[u8], line: usize, col: usize) -> Result<u16> {
    let b = trim_ascii_bytes(raw);
    if !b.is_empty() && b.len() <= 5 {
        let mut acc = 0_u32;
        let mut ok = true;
        for &ch in b {
            if ch.is_ascii_digit() {
                acc = acc * 10 + u32::from(ch - b'0');
            } else {
                ok = false;
                break;
            }
        }
        if ok && acc <= u32::from(u16::MAX) {
            return Ok(acc as u16);
        }
    }
    let s = std::str::from_utf8(b).map_err(|e| WindsolarError::ParseError {
        line,
        column: Some(col),
        message: format!("invalid UTF-8 in day_of_year: {e}"),
    })?;
    s.parse::<u16>().map_err(|e| WindsolarError::ParseError {
        line,
        column: Some(col),
        message: format!("invalid day_of_year: {e}"),
    })
}

#[inline]
fn parse_i32_bytes(raw: &[u8], line: usize, col: usize) -> Result<i32> {
    let b = trim_ascii_bytes(raw);
    if !b.is_empty() && b.len() <= 9 {
        let (neg, digits) = if b[0] == b'-' {
            (true, &b[1..])
        } else if b[0] == b'+' {
            (false, &b[1..])
        } else {
            (false, b)
        };
        if !digits.is_empty() {
            let mut acc = 0_i64;
            let mut ok = true;
            for &ch in digits {
                if ch.is_ascii_digit() {
                    acc = acc * 10 + i64::from(ch - b'0');
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let signed = if neg { -acc } else { acc };
                if (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&signed) {
                    return Ok(signed as i32);
                }
            }
        }
    }
    let s = std::str::from_utf8(b).map_err(|e| WindsolarError::ParseError {
        line,
        column: Some(col),
        message: format!("invalid UTF-8 in year: {e}"),
    })?;
    s.parse::<i32>().map_err(|e| WindsolarError::ParseError {
        line,
        column: Some(col),
        message: format!("invalid year: {e}"),
    })
}

#[derive(Clone, Copy)]
struct HourlyColSpec {
    c_site: usize,
    c_year: Option<usize>,
    c_doy: usize,
    c_hour: usize,
    c_lat: usize,
    c_lon: usize,
    c_elev: Option<usize>,
    c_ghi: usize,
    c_temp: usize,
    c_ws: usize,
    c_wd: Option<usize>,
    c_pres: Option<usize>,
    c_lmp: usize,
    c_tech: Option<usize>,
    c_cap: Option<usize>,
    c_tilt: Option<usize>,
    c_az: Option<usize>,
    min_cols: usize,
    n_hdr: usize,
}

fn new_columnar_site_from_bytes(
    site_id_bytes: &[u8],
    raw_line: &[u8],
    ranges: &[(usize, usize)],
    spec: HourlyColSpec,
    line_num: usize,
) -> Result<HourlySiteColumnar> {
    let field_count = ranges.len();
    let gf = |col: usize| -> &[u8] {
        let (a, b) = ranges[col];
        &raw_line[a..b]
    };
    let site_str = std::str::from_utf8(site_id_bytes).map_err(|e| WindsolarError::ParseError {
        line: line_num,
        column: Some(spec.c_site + 1),
        message: format!("invalid UTF-8 in site_id: {e}"),
    })?;
    let lat = parse_clean_f64_bytes(gf(spec.c_lat), line_num, spec.c_lat + 1)?;
    let lon = parse_clean_f64_bytes(gf(spec.c_lon), line_num, spec.c_lon + 1)?;
    let elev = match spec.c_elev {
        Some(col) if col < field_count => parse_clean_f64_bytes(gf(col), line_num, col + 1)?,
        _ => 0.0,
    };
    let pres = match spec.c_pres {
        Some(col) if col < field_count => {
            let b = trim_ascii_bytes(gf(col));
            if b.is_empty() || b == b"." || b.eq_ignore_ascii_case(b"none") {
                None
            } else {
                Some(parse_clean_f64_bytes(b, line_num, col + 1)?)
            }
        }
        _ => None,
    };
    let tech = match spec.c_tech {
        Some(col) if col < field_count => {
            let b = trim_ascii_bytes(gf(col));
            if b.is_empty() {
                None
            } else {
                let s = std::str::from_utf8(b).map_err(|e| WindsolarError::ParseError {
                    line: line_num,
                    column: Some(col + 1),
                    message: format!("invalid UTF-8 in technology: {e}"),
                })?;
                Some(s.to_string())
            }
        }
        _ => None,
    };
    let cap = spec.c_cap.and_then(|col| {
        if col < field_count {
            parse_opt_f64_bytes(gf(col))
        } else {
            None
        }
    });
    let tilt = spec.c_tilt.and_then(|col| {
        if col < field_count {
            parse_opt_f64_bytes(gf(col))
        } else {
            None
        }
    });
    let az = spec.c_az.and_then(|col| {
        if col < field_count {
            parse_opt_f64_bytes(gf(col))
        } else {
            None
        }
    });
    Ok(HourlySiteColumnar {
        site_id: site_str.to_string(),
        technology: tech,
        capacity_mw: cap,
        tilt_deg: tilt,
        azimuth_deg: az,
        latitude_deg: lat,
        longitude_deg: lon,
        elevation_m: elev,
        pressure_pa: pres,
        year: Vec::with_capacity(8760),
        day_of_year: Vec::with_capacity(8760),
        hour_utc: Vec::with_capacity(8760),
        ghi_w_m2: Vec::with_capacity(8760),
        temp_air_c: Vec::with_capacity(8760),
        wind_speed_m_s: Vec::with_capacity(8760),
        wind_dir_deg: Vec::with_capacity(8760),
        lmp_usd_mwh: Vec::with_capacity(8760),
    })
}

/// Parses one byte-range chunk of an unquoted hourly CSV file.
/// Returns `Ok(None)` if any line contains quotes so caller seamlessly falls back to RFC 4180 parsing.
fn parse_hourly_chunk(
    path: &Path,
    raw_start: u64,
    raw_end: u64,
    is_first: bool,
    spec: HourlyColSpec,
) -> Result<Option<Vec<HourlySiteColumnar>>> {
    use std::io::Seek;

    let mut file = File::open(path)?;
    let mut pos = if is_first {
        file.seek(std::io::SeekFrom::Start(raw_start))?
    } else {
        file.seek(std::io::SeekFrom::Start(raw_start - 1))?
    };
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut line_buf: Vec<u8> = Vec::with_capacity(256);

    if !is_first {
        let skipped = reader.read_until(b'\n', &mut line_buf)?;
        pos += skipped as u64;
        if skipped == 0 || pos >= raw_end {
            return Ok(Some(Vec::new()));
        }
    }

    let mut sites: Vec<HourlySiteColumnar> = Vec::new();
    let mut site_index: HashMap<String, usize> = HashMap::new();
    let mut last_site_idx: Option<usize> = None;
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(spec.n_hdr + 2);
    let mut line_num: usize = 1;

    while pos < raw_end {
        line_buf.clear();
        let bytes_read = reader.read_until(b'\n', &mut line_buf)?;
        if bytes_read == 0 {
            break;
        }
        pos += bytes_read as u64;
        line_num += 1;

        let mut end = line_buf.len();
        while end > 0 && (line_buf[end - 1] == b'\n' || line_buf[end - 1] == b'\r') {
            end -= 1;
        }
        if end == 0 {
            continue;
        }
        let raw_line = &line_buf[..end];
        if raw_line.contains(&b'"') {
            return Ok(None);
        }

        split_unquoted_byte_ranges(raw_line, &mut ranges);
        let field_count = ranges.len();
        if field_count < spec.min_cols {
            return Err(WindsolarError::ParseError {
                line: line_num,
                column: None,
                message: format!(
                    "expected at least {} columns, got {field_count}",
                    spec.min_cols
                ),
            });
        }

        let (sa, sb) = ranges[spec.c_site];
        let site_bytes = trim_ascii_bytes(&raw_line[sa..sb]);
        let s_idx = if let Some(prev) = last_site_idx {
            if sites[prev].site_id.as_bytes() == site_bytes {
                prev
            } else {
                let site_str =
                    std::str::from_utf8(site_bytes).map_err(|e| WindsolarError::ParseError {
                        line: line_num,
                        column: Some(spec.c_site + 1),
                        message: format!("invalid UTF-8 in site_id: {e}"),
                    })?;
                if let Some(&existing) = site_index.get(site_str) {
                    last_site_idx = Some(existing);
                    existing
                } else {
                    let col_site = new_columnar_site_from_bytes(
                        site_bytes, raw_line, &ranges, spec, line_num,
                    )?;
                    let new_idx = sites.len();
                    site_index.insert(col_site.site_id.clone(), new_idx);
                    sites.push(col_site);
                    last_site_idx = Some(new_idx);
                    new_idx
                }
            }
        } else {
            let col_site =
                new_columnar_site_from_bytes(site_bytes, raw_line, &ranges, spec, line_num)?;
            site_index.insert(col_site.site_id.clone(), 0);
            sites.push(col_site);
            last_site_idx = Some(0);
            0
        };

        let year = match spec.c_year {
            Some(col) if col < field_count => {
                let (a, b) = ranges[col];
                parse_i32_bytes(&raw_line[a..b], line_num, col + 1)?
            }
            _ => 2024,
        };
        let (da, db) = ranges[spec.c_doy];
        let doy = parse_u16_bytes(&raw_line[da..db], line_num, spec.c_doy + 1)?;
        let (ha, hb) = ranges[spec.c_hour];
        let hour = parse_clean_f64_bytes(&raw_line[ha..hb], line_num, spec.c_hour + 1)?;
        let (ga, gb) = ranges[spec.c_ghi];
        let ghi = parse_clean_f64_bytes(&raw_line[ga..gb], line_num, spec.c_ghi + 1)?;
        let (ta, tb) = ranges[spec.c_temp];
        let temp = parse_clean_f64_bytes(&raw_line[ta..tb], line_num, spec.c_temp + 1)?;
        let (wa, wb) = ranges[spec.c_ws];
        let ws = parse_clean_f64_bytes(&raw_line[wa..wb], line_num, spec.c_ws + 1)?;
        let wd = match spec.c_wd {
            Some(col) if col < field_count => {
                let (a, b) = ranges[col];
                parse_clean_f64_bytes(&raw_line[a..b], line_num, col + 1)?
            }
            _ => 270.0,
        };
        let (la, lb) = ranges[spec.c_lmp];
        let lmp = parse_clean_f64_bytes(&raw_line[la..lb], line_num, spec.c_lmp + 1)?;

        let site = &mut sites[s_idx];
        site.year.push(year);
        site.day_of_year.push(doy);
        site.hour_utc.push(hour);
        site.ghi_w_m2.push(ghi);
        site.temp_air_c.push(temp);
        site.wind_speed_m_s.push(ws);
        site.wind_dir_deg.push(wd);
        site.lmp_usd_mwh.push(lmp);
    }

    Ok(Some(sites))
}

/// High-throughput streaming loader that groups an hourly site CSV directly into
/// contiguous columnar arrays per site, using `std::thread::scope` chunked parsing
/// and bit-exact fast ASCII float parsing for unquoted files >= 4 MiB.
pub fn load_hourly_sites_columnar(path: &Path) -> Result<Vec<HourlySiteColumnar>> {
    use std::io::Seek;

    let file = File::open(path)?;
    let file_len = file
        .metadata()
        .map(|m| if m.is_file() { m.len() } else { 0 })
        .unwrap_or(0);
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut line_buf = String::with_capacity(256);

    // Read header line
    let header_row = loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            return Err(WindsolarError::EmptySeries {
                context: "io::load_hourly_sites_columnar",
            });
        }
        let s = line_buf
            .trim_start_matches('\u{feff}')
            .trim_end_matches(['\r', '\n']);
        if s.is_empty() {
            continue;
        }
        let tbl = CsvTable::from_str_with_options(
            s,
            CsvOptions {
                has_headers: false,
                ..CsvOptions::default()
            },
        )?;
        if let Some(first) = tbl.rows.into_iter().next() {
            break first;
        }
    };
    let data_start = reader.stream_position().unwrap_or(0);

    let hmap = build_header_map(&header_row);
    let c_site = find_col(&hmap, &["site_id", "station_id"])?;
    let c_year = hmap.get(&normalize_header("year")).copied();
    let c_doy = find_col(&hmap, &["day_of_year", "doy"])?;
    let c_hour = find_col(&hmap, &["hour_utc", "hour"])?;
    let c_lat = find_col(&hmap, &["latitude_deg", "latitude", "lat"])?;
    let c_lon = find_col(&hmap, &["longitude_deg", "longitude", "lon"])?;
    let c_elev = hmap
        .get(&normalize_header("elevation_m"))
        .or_else(|| hmap.get(&normalize_header("elevation")))
        .copied();
    let c_ghi = find_col(&hmap, &["ghi_w_m2", "ghi"])?;
    let c_temp = find_col(&hmap, &["temp_air_c", "temp_c", "temperature_c"])?;
    let c_ws = find_col(&hmap, &["wind_speed_m_s", "wind_speed"])?;
    let c_wd = hmap
        .get(&normalize_header("wind_dir_deg"))
        .or_else(|| hmap.get(&normalize_header("wind_dir")))
        .copied();
    let c_pres = hmap.get(&normalize_header("pressure_pa")).copied();
    let c_lmp = find_col(&hmap, &["lmp_usd_mwh", "lmp", "price_usd_mwh"])?;
    let c_tech = hmap
        .get(&normalize_header("technology"))
        .or_else(|| hmap.get(&normalize_header("tech")))
        .or_else(|| hmap.get(&normalize_header("asset_type")))
        .copied();
    let c_cap = hmap.get(&normalize_header("capacity_mw")).copied();
    let c_tilt = hmap.get(&normalize_header("tilt_deg")).copied();
    let c_az = hmap.get(&normalize_header("azimuth_deg")).copied();

    let min_cols = [
        c_site, c_doy, c_hour, c_lat, c_lon, c_ghi, c_temp, c_ws, c_lmp,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
        + 1;

    let spec = HourlyColSpec {
        c_site,
        c_year,
        c_doy,
        c_hour,
        c_lat,
        c_lon,
        c_elev,
        c_ghi,
        c_temp,
        c_ws,
        c_wd,
        c_pres,
        c_lmp,
        c_tech,
        c_cap,
        c_tilt,
        c_az,
        min_cols,
        n_hdr: header_row.len(),
    };

    const PARALLEL_MIN_BYTES: u64 = 4 * 1024 * 1024;
    if file_len > data_start.saturating_add(PARALLEL_MIN_BYTES) {
        let data_bytes = file_len - data_start;
        let max_chunks = (data_bytes / (2 * 1024 * 1024)).max(1) as usize;
        let hw = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let n_chunks = hw.min(max_chunks).max(1);
        if n_chunks > 1 {
            let chunk_outs: Result<Vec<Option<Vec<HourlySiteColumnar>>>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(n_chunks);
                    for t in 0..n_chunks {
                        let rs = data_start + (data_bytes * (t as u64)) / (n_chunks as u64);
                        let re = data_start + (data_bytes * ((t + 1) as u64)) / (n_chunks as u64);
                        handles.push(
                            scope.spawn(move || parse_hourly_chunk(path, rs, re, t == 0, spec)),
                        );
                    }
                    let mut collected = Vec::with_capacity(handles.len());
                    for h in handles {
                        let res = h.join().map_err(|_| {
                            WindsolarError::IoError("CSV parser worker thread panicked".to_string())
                        })??;
                        collected.push(res);
                    }
                    Ok(collected)
                });

            let maybe_chunks = chunk_outs?;
            if let Some(all_chunks) = maybe_chunks.into_iter().collect::<Option<Vec<_>>>() {
                let mut merged: Vec<HourlySiteColumnar> = Vec::new();
                let mut site_index: HashMap<String, usize> = HashMap::new();
                for chunk_sites in all_chunks {
                    for site in chunk_sites {
                        if let Some(&existing) = site_index.get(&site.site_id) {
                            let dst = &mut merged[existing];
                            dst.year.extend_from_slice(&site.year);
                            dst.day_of_year.extend_from_slice(&site.day_of_year);
                            dst.hour_utc.extend_from_slice(&site.hour_utc);
                            dst.ghi_w_m2.extend_from_slice(&site.ghi_w_m2);
                            dst.temp_air_c.extend_from_slice(&site.temp_air_c);
                            dst.wind_speed_m_s.extend_from_slice(&site.wind_speed_m_s);
                            dst.wind_dir_deg.extend_from_slice(&site.wind_dir_deg);
                            dst.lmp_usd_mwh.extend_from_slice(&site.lmp_usd_mwh);
                        } else {
                            let idx = merged.len();
                            site_index.insert(site.site_id.clone(), idx);
                            merged.push(site);
                        }
                    }
                }
                if merged.is_empty() {
                    return Err(WindsolarError::EmptySeries {
                        context: "io::load_hourly_sites_columnar",
                    });
                }
                return Ok(merged);
            }
            // Quote encountered inside a chunk: fall back to single-threaded RFC 4180 parsing.
            reader.seek(std::io::SeekFrom::Start(data_start))?;
        }
    }

    let mut sites: Vec<HourlySiteColumnar> = Vec::new();
    let mut site_index: HashMap<String, usize> = HashMap::new();
    let mut last_site_idx: Option<usize> = None;
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(header_row.len() + 2);
    let mut quoted_fields: Vec<String> = Vec::new();
    let mut line_num: usize = 1;

    loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_num += 1;
        let raw_line = line_buf.trim_end_matches(['\r', '\n']);
        if raw_line.is_empty() {
            continue;
        }

        let has_quotes = raw_line.as_bytes().contains(&b'"');
        let field_count = if has_quotes {
            let tbl = CsvTable::from_str_with_options(
                raw_line,
                CsvOptions {
                    has_headers: false,
                    ..CsvOptions::default()
                },
            )?;
            quoted_fields = tbl.rows.into_iter().next().unwrap_or_default();
            quoted_fields.len()
        } else {
            split_unquoted_ranges(raw_line, &mut ranges);
            ranges.len()
        };

        if field_count < min_cols {
            return Err(WindsolarError::ParseError {
                line: line_num,
                column: None,
                message: format!("expected at least {min_cols} columns, got {field_count}"),
            });
        }

        let get_field = |col: usize| -> &str {
            if has_quotes {
                quoted_fields[col].as_str()
            } else {
                let (a, b) = ranges[col];
                &raw_line[a..b]
            }
        };

        let site_str = get_field(c_site).trim();
        let s_idx = if let Some(prev) = last_site_idx {
            if sites[prev].site_id == site_str {
                prev
            } else if let Some(&existing) = site_index.get(site_str) {
                last_site_idx = Some(existing);
                existing
            } else {
                let lat = parse_clean_f64(get_field(c_lat), line_num, c_lat + 1)?;
                let lon = parse_clean_f64(get_field(c_lon), line_num, c_lon + 1)?;
                let elev = match c_elev {
                    Some(col) if col < field_count => {
                        parse_clean_f64(get_field(col), line_num, col + 1)?
                    }
                    _ => 0.0,
                };
                let pres = match c_pres {
                    Some(col) if col < field_count => {
                        let s = get_field(col).trim();
                        if s.is_empty() || s == "." || s.eq_ignore_ascii_case("none") {
                            None
                        } else {
                            Some(parse_clean_f64(s, line_num, col + 1)?)
                        }
                    }
                    _ => None,
                };
                let tech = c_tech.and_then(|col| {
                    if col < field_count {
                        let s = get_field(col).trim();
                        if s.is_empty() {
                            None
                        } else {
                            Some(s.to_string())
                        }
                    } else {
                        None
                    }
                });
                let cap = c_cap.and_then(|col| {
                    if col < field_count {
                        parse_eia_opt_f64(get_field(col))
                    } else {
                        None
                    }
                });
                let tilt = c_tilt.and_then(|col| {
                    if col < field_count {
                        parse_eia_opt_f64(get_field(col))
                    } else {
                        None
                    }
                });
                let az = c_az.and_then(|col| {
                    if col < field_count {
                        parse_eia_opt_f64(get_field(col))
                    } else {
                        None
                    }
                });
                let new_idx = sites.len();
                let owned = site_str.to_string();
                site_index.insert(owned.clone(), new_idx);
                sites.push(HourlySiteColumnar {
                    site_id: owned,
                    technology: tech,
                    capacity_mw: cap,
                    tilt_deg: tilt,
                    azimuth_deg: az,
                    latitude_deg: lat,
                    longitude_deg: lon,
                    elevation_m: elev,
                    pressure_pa: pres,
                    year: Vec::with_capacity(8760),
                    day_of_year: Vec::with_capacity(8760),
                    hour_utc: Vec::with_capacity(8760),
                    ghi_w_m2: Vec::with_capacity(8760),
                    temp_air_c: Vec::with_capacity(8760),
                    wind_speed_m_s: Vec::with_capacity(8760),
                    wind_dir_deg: Vec::with_capacity(8760),
                    lmp_usd_mwh: Vec::with_capacity(8760),
                });
                last_site_idx = Some(new_idx);
                new_idx
            }
        } else {
            let lat = parse_clean_f64(get_field(c_lat), line_num, c_lat + 1)?;
            let lon = parse_clean_f64(get_field(c_lon), line_num, c_lon + 1)?;
            let elev = match c_elev {
                Some(col) if col < field_count => {
                    parse_clean_f64(get_field(col), line_num, col + 1)?
                }
                _ => 0.0,
            };
            let pres = match c_pres {
                Some(col) if col < field_count => {
                    let s = get_field(col).trim();
                    if s.is_empty() || s == "." || s.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        Some(parse_clean_f64(s, line_num, col + 1)?)
                    }
                }
                _ => None,
            };
            let tech = c_tech.and_then(|col| {
                if col < field_count {
                    let s = get_field(col).trim();
                    if s.is_empty() {
                        None
                    } else {
                        Some(s.to_string())
                    }
                } else {
                    None
                }
            });
            let cap = c_cap.and_then(|col| {
                if col < field_count {
                    parse_eia_opt_f64(get_field(col))
                } else {
                    None
                }
            });
            let tilt = c_tilt.and_then(|col| {
                if col < field_count {
                    parse_eia_opt_f64(get_field(col))
                } else {
                    None
                }
            });
            let az = c_az.and_then(|col| {
                if col < field_count {
                    parse_eia_opt_f64(get_field(col))
                } else {
                    None
                }
            });
            let owned = site_str.to_string();
            site_index.insert(owned.clone(), 0);
            sites.push(HourlySiteColumnar {
                site_id: owned,
                technology: tech,
                capacity_mw: cap,
                tilt_deg: tilt,
                azimuth_deg: az,
                latitude_deg: lat,
                longitude_deg: lon,
                elevation_m: elev,
                pressure_pa: pres,
                year: Vec::with_capacity(8760),
                day_of_year: Vec::with_capacity(8760),
                hour_utc: Vec::with_capacity(8760),
                ghi_w_m2: Vec::with_capacity(8760),
                temp_air_c: Vec::with_capacity(8760),
                wind_speed_m_s: Vec::with_capacity(8760),
                wind_dir_deg: Vec::with_capacity(8760),
                lmp_usd_mwh: Vec::with_capacity(8760),
            });
            last_site_idx = Some(0);
            0
        };

        let year = match c_year {
            Some(col) if col < field_count => {
                get_field(col)
                    .trim()
                    .parse::<i32>()
                    .map_err(|e| WindsolarError::ParseError {
                        line: line_num,
                        column: Some(col + 1),
                        message: format!("invalid year: {e}"),
                    })?
            }
            _ => 2024,
        };
        let doy =
            get_field(c_doy)
                .trim()
                .parse::<u16>()
                .map_err(|e| WindsolarError::ParseError {
                    line: line_num,
                    column: Some(c_doy + 1),
                    message: format!("invalid day_of_year: {e}"),
                })?;
        let hour = parse_clean_f64(get_field(c_hour), line_num, c_hour + 1)?;
        let ghi = parse_clean_f64(get_field(c_ghi), line_num, c_ghi + 1)?;
        let temp = parse_clean_f64(get_field(c_temp), line_num, c_temp + 1)?;
        let ws = parse_clean_f64(get_field(c_ws), line_num, c_ws + 1)?;
        let wd = match c_wd {
            Some(col) if col < field_count => parse_clean_f64(get_field(col), line_num, col + 1)?,
            _ => 270.0,
        };
        let lmp = parse_clean_f64(get_field(c_lmp), line_num, c_lmp + 1)?;

        let site = &mut sites[s_idx];
        site.year.push(year);
        site.day_of_year.push(doy);
        site.hour_utc.push(hour);
        site.ghi_w_m2.push(ghi);
        site.temp_air_c.push(temp);
        site.wind_speed_m_s.push(ws);
        site.wind_dir_deg.push(wd);
        site.lmp_usd_mwh.push(lmp);
    }

    if sites.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "io::load_hourly_sites_columnar",
        });
    }
    Ok(sites)
}

/// Writes a formatted JSON string to `path`, creating parent directories when needed.
pub fn write_json_file(path: &Path, json: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, json)?;
    Ok(())
}

/// Streams and loads hourly site weather and LMP records from a CSV file.
pub fn load_hourly_site_records(path: &Path) -> Result<Vec<HourlySiteRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(128 * 1024, file);
    let mut csv = CsvReader::new(reader, CsvOptions::default());

    let Some(header_row) = csv.next_record()? else {
        return Err(WindsolarError::EmptySeries {
            context: "io::load_hourly_site_records",
        });
    };
    let hmap = build_header_map(&header_row);

    let c_site = find_col(&hmap, &["site_id", "station_id"])?;
    let c_year = find_col(&hmap, &["year"])?;
    let c_doy = find_col(&hmap, &["day_of_year", "doy"])?;
    let c_hour = find_col(&hmap, &["hour_utc", "hour"])?;
    let c_lat = find_col(&hmap, &["latitude_deg", "latitude", "lat"])?;
    let c_lon = find_col(&hmap, &["longitude_deg", "longitude", "lon"])?;
    let c_elev = find_col(&hmap, &["elevation_m", "elevation"])?;
    let c_ghi = find_col(&hmap, &["ghi_w_m2", "ghi"])?;
    let c_temp = find_col(&hmap, &["temp_air_c", "temp_c", "temperature_c"])?;
    let c_ws = find_col(&hmap, &["wind_speed_m_s", "wind_speed"])?;
    let c_wd = find_col(&hmap, &["wind_dir_deg", "wind_dir"])?;
    let c_pres = hmap.get(&normalize_header("pressure_pa")).copied();
    let c_lmp = find_col(&hmap, &["lmp_usd_mwh", "lmp", "price_usd_mwh"])?;

    let min_cols = [
        c_site, c_year, c_doy, c_hour, c_lat, c_lon, c_elev, c_ghi, c_temp, c_ws, c_wd, c_lmp,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
        + 1;

    let mut records = Vec::new();
    while let Some(row) = csv.next_record()? {
        let line = csv.line_number();
        if row.len() < min_cols {
            return Err(WindsolarError::ParseError {
                line,
                column: None,
                message: format!("expected at least {min_cols} columns, got {}", row.len()),
            });
        }
        let year = row[c_year]
            .trim()
            .parse::<i32>()
            .map_err(|e| WindsolarError::ParseError {
                line,
                column: Some(c_year + 1),
                message: format!("invalid year: {e}"),
            })?;
        let day_of_year =
            row[c_doy]
                .trim()
                .parse::<u16>()
                .map_err(|e| WindsolarError::ParseError {
                    line,
                    column: Some(c_doy + 1),
                    message: format!("invalid day_of_year: {e}"),
                })?;
        let pressure_pa = match c_pres {
            Some(idx) if idx < row.len() => {
                let s = row[idx].trim();
                if s.is_empty() || s == "." || s.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(parse_clean_f64(s, line, idx + 1)?)
                }
            }
            _ => None,
        };

        records.push(HourlySiteRecord {
            site_id: row[c_site].trim().to_string(),
            year,
            day_of_year,
            hour_utc: parse_clean_f64(&row[c_hour], line, c_hour + 1)?,
            latitude_deg: parse_clean_f64(&row[c_lat], line, c_lat + 1)?,
            longitude_deg: parse_clean_f64(&row[c_lon], line, c_lon + 1)?,
            elevation_m: parse_clean_f64(&row[c_elev], line, c_elev + 1)?,
            ghi_w_m2: parse_clean_f64(&row[c_ghi], line, c_ghi + 1)?,
            temp_air_c: parse_clean_f64(&row[c_temp], line, c_temp + 1)?,
            wind_speed_m_s: parse_clean_f64(&row[c_ws], line, c_ws + 1)?,
            wind_dir_deg: parse_clean_f64(&row[c_wd], line, c_wd + 1)?,
            pressure_pa,
            lmp_usd_mwh: parse_clean_f64(&row[c_lmp], line, c_lmp + 1)?,
        });
    }

    Ok(records)
}

/// Loads wind and solar generator records from an EIA Form 860 CSV file.
///
/// Automatically detects and skips EIA Form 860's single-row title banner if present.
pub fn load_eia860_renewables(path: &Path) -> Result<Vec<Eia860GeneratorRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(128 * 1024, file);
    let mut csv = CsvReader::new(reader, CsvOptions::default());

    let Some(first) = csv.next_record()? else {
        return Err(WindsolarError::EmptySeries {
            context: "io::load_eia860_renewables",
        });
    };

    // EIA Form 860 files often have a title banner row before the actual column headers.
    let mut hmap = build_header_map(&first);
    if !hmap.contains_key("plant code") {
        let Some(second) = csv.next_record()? else {
            return Err(WindsolarError::EmptySeries {
                context: "io::load_eia860_renewables (missing header row after banner)",
            });
        };
        hmap = build_header_map(&second);
    }

    let c_plant = find_col(&hmap, &["Plant Code"])?;
    let c_gen = find_col(&hmap, &["Generator ID"])?;
    let c_state = find_col(&hmap, &["State"])?;
    let c_pm = find_col(&hmap, &["Prime Mover"])?;
    let c_mw = find_col(&hmap, &["Nameplate Capacity (MW)"])?;
    let c_year = find_col(&hmap, &["Operating Year"])?;
    let c_fuel = hmap.get(&normalize_header("Energy Source 1")).copied();

    let min_cols = [c_plant, c_gen, c_state, c_pm, c_mw, c_year]
        .into_iter()
        .max()
        .unwrap_or(0)
        + 1;

    let mut out = Vec::new();
    while let Some(row) = csv.next_record()? {
        if row.len() < min_cols {
            continue;
        }
        let pm = row[c_pm].trim();
        let fuel = c_fuel
            .and_then(|i| row.get(i))
            .map(|s| s.trim())
            .unwrap_or("");
        let is_wind_solar = matches!(fuel, "SUN" | "WND") || matches!(pm, "PV" | "WT" | "WS");
        if !is_wind_solar {
            continue;
        }

        let Some(plant_id) = row[c_plant].trim().parse::<u32>().ok() else {
            continue;
        };
        let Some(nameplate_mw) = parse_eia_opt_f64(&row[c_mw]) else {
            continue;
        };
        if nameplate_mw <= 0.0 {
            continue;
        }
        let operating_year = row[c_year]
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|y| y.is_finite() && *y >= 1900.0 && *y <= 2100.0)
            .map(|y| y.round() as u16)
            .unwrap_or(0);

        out.push(Eia860GeneratorRecord {
            plant_id,
            generator_id: row[c_gen].trim().to_string(),
            state: row[c_state].trim().to_string(),
            prime_mover: pm.to_string(),
            nameplate_mw,
            operating_year,
        });
    }

    Ok(out)
}

/// Loads wind and solar plant monthly generation records from an EIA Form 923 CSV file.
///
/// Correctly handles multi-line quoted headers (`"Netgen\nJanuary"`, etc.) and EIA `.`
/// missing-value markers.
pub fn load_eia923_renewables(path: &Path) -> Result<Vec<Eia923PlantRecord>> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(128 * 1024, file);
    let mut csv = CsvReader::new(reader, CsvOptions::default());

    let Some(first) = csv.next_record()? else {
        return Err(WindsolarError::EmptySeries {
            context: "io::load_eia923_renewables",
        });
    };
    let mut hmap = build_header_map(&first);
    // Support up to 6 optional EIA banner lines if an Excel-exported sheet carries preamble rows
    for _ in 0..6 {
        if hmap.contains_key("plant id") {
            break;
        }
        let Some(next_row) = csv.next_record()? else {
            break;
        };
        hmap = build_header_map(&next_row);
    }

    let c_plant = find_col(&hmap, &["Plant Id"])?;
    let c_state = find_col(&hmap, &["Plant State", "State"])?;
    let c_pm = find_col(&hmap, &["Reported Prime Mover"])?;
    let c_fuel = find_col(&hmap, &["Reported Fuel Type Code"])?;
    let c_ann = find_col(&hmap, &["Net Generation (Megawatthours)"])?;

    let month_names = [
        "Netgen January",
        "Netgen February",
        "Netgen March",
        "Netgen April",
        "Netgen May",
        "Netgen June",
        "Netgen July",
        "Netgen August",
        "Netgen September",
        "Netgen October",
        "Netgen November",
        "Netgen December",
    ];
    let mut c_months = [0_usize; 12];
    for (m, &name) in month_names.iter().enumerate() {
        c_months[m] = find_col(&hmap, &[name])?;
    }

    let min_cols = [c_plant, c_state, c_pm, c_fuel, c_ann]
        .into_iter()
        .chain(c_months)
        .max()
        .unwrap_or(0)
        + 1;

    let mut out = Vec::new();
    while let Some(row) = csv.next_record()? {
        if row.len() < min_cols {
            continue;
        }
        let pm = row[c_pm].trim();
        let fuel = row[c_fuel].trim();
        let is_wind_solar = matches!(fuel, "SUN" | "WND") || matches!(pm, "PV" | "WT" | "WS");
        if !is_wind_solar {
            continue;
        }

        let Some(plant_id) = row[c_plant].trim().parse::<u32>().ok() else {
            continue;
        };
        let mut monthly = [0.0_f64; 12];
        let mut month_sum = 0.0_f64;
        for (m, &idx) in c_months.iter().enumerate() {
            let v = parse_eia_opt_f64(&row[idx]).unwrap_or(0.0);
            monthly[m] = v;
            month_sum += v;
        }
        let annual = parse_eia_opt_f64(&row[c_ann]).unwrap_or(month_sum);

        out.push(Eia923PlantRecord {
            plant_id,
            state: row[c_state].trim().to_string(),
            prime_mover: pm.to_string(),
            fuel_type: fuel.to_string(),
            monthly_net_gen_mwh: monthly,
            annual_net_gen_mwh: annual,
        });
    }

    Ok(out)
}

/// Minimal zero-dependency deterministic JSON formatter for CLI and benchmark output.
#[derive(Debug, Clone, Default)]
pub struct JsonWriter {
    buf: String,
    stack_needs_comma: Vec<bool>,
}

impl JsonWriter {
    /// Creates an empty JSON formatting buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            stack_needs_comma: Vec::new(),
        }
    }

    /// Escapes a string slice according to RFC 8259 and returns a quoted JSON string.
    #[must_use]
    pub fn escape_str(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    /// Formats a finite `f64` as a full IEEE-754 precision RFC 8259 JSON number,
    /// or `"null"` if non-finite.
    #[must_use]
    pub fn format_f64(value: f64) -> String {
        if !value.is_finite() {
            return "null".to_string();
        }
        if value == 0.0 {
            return "0".to_string();
        }
        let abs = value.abs();
        if (1e-4..1e15).contains(&abs) {
            format!("{value}")
        } else {
            format!("{value:.16e}")
        }
    }

    /// Appends raw pre-formatted JSON text to the internal buffer.
    pub fn push_raw(&mut self, fragment: &str) {
        self.buf.push_str(fragment);
    }

    fn write_comma_if_needed(&mut self) {
        if let Some(needs) = self.stack_needs_comma.last_mut() {
            if *needs {
                self.buf.push(',');
            } else {
                *needs = true;
            }
        }
    }

    /// Begins a JSON object `{`.
    pub fn begin_object(&mut self) {
        self.write_comma_if_needed();
        self.buf.push('{');
        self.stack_needs_comma.push(false);
    }

    /// Ends a JSON object `}`.
    pub fn end_object(&mut self) {
        let _ = self.stack_needs_comma.pop();
        self.buf.push('}');
    }

    /// Begins a JSON array `[`.
    pub fn begin_array(&mut self) {
        self.write_comma_if_needed();
        self.buf.push('[');
        self.stack_needs_comma.push(false);
    }

    /// Ends a JSON array `]`.
    pub fn end_array(&mut self) {
        let _ = self.stack_needs_comma.pop();
        self.buf.push(']');
    }

    /// Writes an object key prefix `"key":` followed by resetting container comma tracking for value.
    pub fn key(&mut self, name: &str) {
        self.write_comma_if_needed();
        self.buf.push_str(&Self::escape_str(name));
        self.buf.push(':');
    }

    /// Writes a `"key":"value"` string field inside an object.
    pub fn field_str(&mut self, name: &str, value: &str) {
        self.key(name);
        self.buf.push_str(&Self::escape_str(value));
    }

    /// Writes a `"key":number` finite `f64` field inside an object.
    pub fn field_f64(&mut self, name: &str, value: f64) {
        self.key(name);
        self.buf.push_str(&Self::format_f64(value));
    }

    /// Writes a `"key":number` finite `f64` field using full IEEE-754 round-trip precision.
    pub fn field_f64_exact(&mut self, name: &str, value: f64) {
        self.key(name);
        if value.is_finite() {
            self.buf.push_str(&format!("{value}"));
        } else {
            self.buf.push_str("null");
        }
    }

    /// Appends a finite `f64` element inside a JSON array.
    pub fn push_f64(&mut self, value: f64) {
        self.write_comma_if_needed();
        self.buf.push_str(&Self::format_f64(value));
    }

    /// Writes a `"key":number|null` optional `f64` field inside an object.
    pub fn field_opt_f64(&mut self, name: &str, value: Option<f64>) {
        self.key(name);
        match value {
            Some(v) => self.buf.push_str(&Self::format_f64(v)),
            None => self.buf.push_str("null"),
        }
    }

    /// Writes a `"key":integer` `usize` field inside an object.
    pub fn field_usize(&mut self, name: &str, value: usize) {
        self.key(name);
        self.buf.push_str(&value.to_string());
    }

    /// Writes a `"key":bool` field inside an object.
    pub fn field_bool(&mut self, name: &str, value: bool) {
        self.key(name);
        self.buf.push_str(if value { "true" } else { "false" });
    }

    /// Begins a named object field `"key":{`.
    pub fn begin_object_field(&mut self, name: &str) {
        self.key(name);
        self.buf.push('{');
        self.stack_needs_comma.push(false);
    }

    /// Begins a named array field `"key":[`.
    pub fn begin_array_field(&mut self, name: &str) {
        self.key(name);
        self.buf.push('[');
        self.stack_needs_comma.push(false);
    }

    /// Consumes the writer and returns the formatted JSON string.
    #[must_use]
    pub fn finish(self) -> String {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4180_parser_handles_embedded_newlines_and_escaped_quotes() {
        let csv_data =
            "id,\"Multi\nLine\",note,val\n1,\"hello \"\"world\"\"\",ok,12.5\n2,plain,yes,3.25\n";
        let tbl = CsvTable::from_str_with_options(csv_data, CsvOptions::default())
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert_eq!(tbl.headers.len(), 4);
        assert_eq!(tbl.rows.len(), 2);
        let col_ml = tbl.col_index("Multi Line").ok().unwrap_or(99);
        assert_eq!(col_ml, 1);
        assert_eq!(tbl.rows[0][1], "hello \"world\"");
        let val = tbl.parse_f64(0, 3).ok().unwrap_or(0.0);
        assert!((val - 12.5).abs() < 1e-15);
    }

    #[test]
    fn json_writer_emits_valid_structured_json() {
        let mut jw = JsonWriter::new();
        jw.begin_object();
        jw.field_str("site", "TX-01");
        jw.field_f64("cf", 0.345);
        jw.field_opt_f64("vf", None);
        jw.begin_object_field("risk");
        jw.field_f64("p90", 123.45);
        jw.end_object();
        jw.end_object();
        let s = jw.finish();
        assert!(s.contains("\"site\":\"TX-01\""));
        assert!(s.contains("\"vf\":null"));
        assert!(s.contains("\"risk\":{\"p90\":123.45}"));
    }
}
