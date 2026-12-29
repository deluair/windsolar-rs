//! Error types and input validation helpers for `windsolar-core`.
//!
//! All public library entry points return [`Result<T>`] and never panic via
//! `unwrap()` or `expect()`.

use std::fmt;

/// Convenience alias for fallible operations in `windsolar-core`.
pub type Result<T> = std::result::Result<T, WindsolarError>;

/// Comprehensive error enumeration covering validation, numerical, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum WindsolarError {
    /// An argument violates a domain constraint or logical invariant.
    InvalidInput {
        /// Name of the offending parameter or field.
        field: &'static str,
        /// Human-readable explanation of the violation.
        reason: String,
    },
    /// Two or more vectors, slices, or matrix axes have incompatible lengths.
    DimensionMismatch {
        /// Expected length or dimension.
        expected: usize,
        /// Observed length or dimension.
        actual: usize,
        /// Operation or struct where the mismatch occurred.
        context: &'static str,
    },
    /// A required input series or collection is empty or has too few elements.
    EmptySeries {
        /// Context describing the required input series.
        context: &'static str,
    },
    /// A `NaN` or infinite (`+/-inf`) floating-point value was encountered.
    NonFiniteValue {
        /// Name of the field or variable containing the non-finite value.
        field: &'static str,
        /// Optional element index when checking a slice or table.
        index: Option<usize>,
    },
    /// A numeric parameter lies outside its closed or open physical domain.
    OutOfRange {
        /// Name of the parameter.
        field: &'static str,
        /// Provided value.
        value: f64,
        /// Lower bound of valid range.
        min: f64,
        /// Upper bound of valid range.
        max: f64,
    },
    /// An iterative numerical solver (e.g., Weibull MLE Newton-Raphson) did not converge.
    ConvergenceFailed {
        /// Name of the numerical algorithm.
        algorithm: &'static str,
        /// Number of iterations attempted.
        iterations: usize,
        /// Final residual or gradient norm at termination.
        residual: f64,
    },
    /// A linear system or information matrix is singular or numerically rank-deficient.
    SingularMatrix {
        /// Matrix or algorithm context.
        context: &'static str,
    },
    /// A knot vector expected to be strictly increasing violated monotonicity.
    NotMonotonic {
        /// Knot sequence or curve context.
        context: &'static str,
        /// First index `i` where `x[i] <= x[i - 1]`.
        index: usize,
    },
    /// An underlying filesystem or stream I/O failure.
    IoError(String),
    /// A CSV or structured text parsing failure.
    ParseError {
        /// 1-based line or record number where parsing failed.
        line: usize,
        /// Optional 1-based column index.
        column: Option<usize>,
        /// Detailed parsing diagnostic.
        message: String,
    },
    /// Placeholder error for scaffolded methods awaiting implementation.
    NotImplemented(&'static str),
}

impl fmt::Display for WindsolarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid input for `{field}`: {reason}")
            }
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::EmptySeries { context } => {
                write!(f, "empty or insufficient series in {context}")
            }
            Self::NonFiniteValue { field, index } => match index {
                Some(idx) => write!(f, "non-finite value in `{field}` at index {idx}"),
                None => write!(f, "non-finite value in `{field}`"),
            },
            Self::OutOfRange {
                field,
                value,
                min,
                max,
            } => write!(
                f,
                "value out of range for `{field}`: {value} not in [{min}, {max}]"
            ),
            Self::ConvergenceFailed {
                algorithm,
                iterations,
                residual,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual = {residual:.3e})"
            ),
            Self::SingularMatrix { context } => {
                write!(f, "singular or ill-conditioned matrix in {context}")
            }
            Self::NotMonotonic { context, index } => {
                write!(
                    f,
                    "strictly increasing monotonicity violated in {context} at index {index}"
                )
            }
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
            Self::ParseError {
                line,
                column,
                message,
            } => match column {
                Some(col) => write!(f, "parse error at line {line}, column {col}: {message}"),
                None => write!(f, "parse error at line {line}: {message}"),
            },
            Self::NotImplemented(symbol) => {
                write!(f, "not yet implemented: {symbol}")
            }
        }
    }
}

impl std::error::Error for WindsolarError {}

impl From<std::io::Error> for WindsolarError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}

/// Ensures `value` is finite (`!is_nan() && !is_infinite()`).
#[inline]
pub fn check_finite(field: &'static str, value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(WindsolarError::NonFiniteValue { field, index: None })
    }
}

/// Ensures `value` is finite and lies in the closed interval `[min, max]`.
#[inline]
pub fn check_range(field: &'static str, value: f64, min: f64, max: f64) -> Result<f64> {
    check_finite(field, value)?;
    if value < min || value > max {
        Err(WindsolarError::OutOfRange {
            field,
            value,
            min,
            max,
        })
    } else {
        Ok(value)
    }
}

/// Ensures `value` is finite and strictly greater than zero.
#[inline]
pub fn check_positive(field: &'static str, value: f64) -> Result<f64> {
    check_finite(field, value)?;
    if value <= 0.0 {
        Err(WindsolarError::InvalidInput {
            field,
            reason: format!("expected strictly positive value, got {value}"),
        })
    } else {
        Ok(value)
    }
}

/// Ensures `value` is finite and greater than or equal to zero.
#[inline]
pub fn check_non_negative(field: &'static str, value: f64) -> Result<f64> {
    check_finite(field, value)?;
    if value < 0.0 {
        Err(WindsolarError::InvalidInput {
            field,
            reason: format!("expected non-negative value, got {value}"),
        })
    } else {
        Ok(value)
    }
}

/// Ensures all elements of `slice` are finite using a 4x-unrolled SIMD-friendly scan.
#[inline]
pub fn check_slice_finite(field: &'static str, slice: &[f64]) -> Result<()> {
    let (chunks, rem) = slice.as_chunks::<4>();
    let rem_offset = chunks.len() * 4;
    for (c_idx, chunk) in chunks.iter().enumerate() {
        if !(chunk[0].is_finite()
            & chunk[1].is_finite()
            & chunk[2].is_finite()
            & chunk[3].is_finite())
        {
            let base = c_idx * 4;
            for (k, &v) in chunk.iter().enumerate() {
                if !v.is_finite() {
                    return Err(WindsolarError::NonFiniteValue {
                        field,
                        index: Some(base + k),
                    });
                }
            }
        }
    }
    for (k, &v) in rem.iter().enumerate() {
        if !v.is_finite() {
            return Err(WindsolarError::NonFiniteValue {
                field,
                index: Some(rem_offset + k),
            });
        }
    }
    Ok(())
}
