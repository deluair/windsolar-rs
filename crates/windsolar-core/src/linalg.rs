//! Numerical linear algebra, compensated summation, online moments,
//! special functions, probability distributions, and $C^2$ cubic spline
//! interpolation in pure `std` Rust.

use crate::error::{check_finite, check_positive, check_slice_finite, Result, WindsolarError};

/// Kahan-Babuška-Neumaier compensated summation accumulator.
///
/// Prevents $O(N \varepsilon_{\text{mach}})$ rounding drift when summing long
/// hourly generation, irradiance, or revenue series across millions of site-hours.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    /// Creates a new zero-initialized compensated accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds a finite observation `x` using Neumaier's improved compensation step.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.compensation += (self.sum - t) + x;
        } else {
            self.compensation += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total `sum + compensation`.
    #[must_use]
    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// 4x-unrolled inner dot product $\sum_i a_i b_i$ exposing 4 independent
/// accumulator lanes for NEON / AVX2 SIMD auto-vectorization and pairwise tree reduction.
#[inline]
pub(crate) fn dot_raw_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let (chunks_a, rem_a) = a[..n].as_chunks::<4>();
    let (chunks_b, rem_b) = b[..n].as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
    }
    let mut tail = 0.0_f64;
    for (&va, &vb) in rem_a.iter().zip(rem_b.iter()) {
        tail += va * vb;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// 4x-unrolled slice sum $\sum_i a_i$ with 4 independent SIMD lanes.
#[inline]
pub(crate) fn sum_raw_unrolled4(a: &[f64]) -> f64 {
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let (chunks, rem) = a.as_chunks::<4>();
    for c in chunks {
        acc0 += c[0];
        acc1 += c[1];
        acc2 += c[2];
        acc3 += c[3];
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        tail += v;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// 4x-unrolled SAXPY/DAXPY update $y_i \leftarrow y_i + \alpha x_i$.
#[inline]
pub(crate) fn axpy_raw_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    let (chunks_y, rem_y) = y[..n].as_chunks_mut::<4>();
    let (chunks_x, rem_x) = x[..n].as_chunks::<4>();
    for (cy, cx) in chunks_y.iter_mut().zip(chunks_x.iter()) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (yi, &xi) in rem_y.iter_mut().zip(rem_x.iter()) {
        *yi += alpha * xi;
    }
}

/// Validated 4x-unrolled slice sum $\sum_i a_i$ over a finite slice.
pub fn sum_unrolled4(a: &[f64]) -> Result<f64> {
    check_slice_finite("a", a)?;
    Ok(sum_raw_unrolled4(a))
}

/// Validated 4x-unrolled dot product $\mathbf{a}^T \mathbf{b}$ over equal-length finite slices.
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(WindsolarError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
            context: "linalg::dot_unrolled4",
        });
    }
    check_slice_finite("a", a)?;
    check_slice_finite("b", b)?;
    Ok(dot_raw_unrolled4(a, b))
}

/// One-pass Welford accumulator for numerically stable mean and variance.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordAccumulator {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordAccumulator {
    /// Creates an empty Welford accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Incorporates a single observation into the running moments.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Number of observations accumulated so far.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Sample mean, or `None` if no observations have been added.
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Unbiased sample variance with Bessel correction ($n - 1$ denominator).
    #[must_use]
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Population variance ($n$ denominator).
    #[must_use]
    pub fn population_variance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }
}

/// One-pass bivariate Welford accumulator for numerically stable means,
/// variances, covariance, and Pearson correlation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BivariateWelford {
    count: usize,
    mean_x: f64,
    mean_y: f64,
    m2_x: f64,
    m2_y: f64,
    c_xy: f64,
}

impl BivariateWelford {
    /// Creates an empty bivariate accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean_x: 0.0,
            mean_y: 0.0,
            m2_x: 0.0,
            m2_y: 0.0,
            c_xy: 0.0,
        }
    }

    /// Incorporates one paired observation `(x, y)`.
    #[inline]
    pub fn push(&mut self, x: f64, y: f64) {
        self.count += 1;
        let n = self.count as f64;
        let dx = x - self.mean_x;
        let dy = y - self.mean_y;
        self.mean_x += dx / n;
        self.mean_y += dy / n;
        let dx2 = x - self.mean_x;
        let dy2 = y - self.mean_y;
        self.m2_x += dx * dx2;
        self.m2_y += dy * dy2;
        self.c_xy += dx * dy2;
    }

    /// Number of paired observations.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Mean of `x`.
    #[must_use]
    pub fn mean_x(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean_x)
        }
    }

    /// Mean of `y`.
    #[must_use]
    pub fn mean_y(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean_y)
        }
    }

    /// Population variance of `x` ($1/n$ denominator).
    #[must_use]
    pub fn population_variance_x(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2_x / (self.count as f64))
        }
    }

    /// Population variance of `y` ($1/n$ denominator).
    #[must_use]
    pub fn population_variance_y(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2_y / (self.count as f64))
        }
    }

    /// Population covariance $\frac{1}{n}\sum (x_i - \bar{x})(y_i - \bar{y})$.
    #[must_use]
    pub fn population_covariance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.c_xy / (self.count as f64))
        }
    }

    /// Unbiased sample covariance ($n - 1$ denominator).
    #[must_use]
    pub fn sample_covariance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.c_xy / ((self.count - 1) as f64))
        }
    }

    /// Pearson correlation coefficient in `[-1, 1]`, returning `0.0` if either
    /// series has zero variance or fewer than 2 observations.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        if self.count < 2 || self.m2_x <= 0.0 || self.m2_y <= 0.0 {
            return 0.0;
        }
        let denom = (self.m2_x * self.m2_y).sqrt();
        if denom <= 0.0 || !denom.is_finite() {
            0.0
        } else {
            (self.c_xy / denom).clamp(-1.0, 1.0)
        }
    }
}

/// Row-major dense matrix backed by a contiguous `Vec<f64>`.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

/// Threshold dimension above which dense matrix multiplication, Cholesky,
/// LU, and Householder QR automatically dispatch to L1/L2 cache-blocked algorithms.
const DENSE_BLOCK_THRESHOLD: usize = 64;

/// Cache-blocking tile sizes tuned for 32 KiB L1d / 512 KiB L2 caches.
const GEMM_MC: usize = 64;
const GEMM_KC: usize = 64;
const GEMM_NC: usize = 64;
const CHOL_NB: usize = 64;
const LU_NB: usize = 64;
const QR_NB: usize = 32;

/// Reusable pre-allocated scratch workspace for zero-allocation dense linear
/// algebra (`matmul_into_with_scratch`, `lu_solve_with_scratch`,
/// `cholesky_decompose_with_scratch`, `cholesky_solve_with_scratch`, and
/// `qr_least_squares_with_scratch`).
#[derive(Debug, Clone, Default)]
pub struct LinalgScratch {
    b_pack: Vec<f64>,
    a_work: Vec<f64>,
    rhs_work: Vec<f64>,
    scale: Vec<f64>,
    perm: Vec<usize>,
    vec_work1: Vec<f64>,
    vec_work2: Vec<f64>,
    wy_v: Vec<f64>,
    wy_v_t: Vec<f64>,
    wy_t: Vec<f64>,
    wy_w: Vec<f64>,
    wy_tau: Vec<f64>,
}

impl LinalgScratch {
    /// Creates an empty scratch workspace that grows lazily on first use and is
    /// subsequently reused with zero heap allocations.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates scratch buffers sized for dense operations up to `max_rows x max_cols`.
    #[must_use]
    pub fn with_capacity(max_rows: usize, max_cols: usize) -> Self {
        let max_dim = max_rows.max(max_cols);
        Self {
            b_pack: Vec::with_capacity(GEMM_KC * GEMM_NC),
            a_work: Vec::with_capacity(max_rows.saturating_mul(max_cols)),
            rhs_work: Vec::with_capacity(max_rows),
            scale: Vec::with_capacity(max_dim),
            perm: Vec::with_capacity(max_dim),
            vec_work1: Vec::with_capacity(max_dim.saturating_mul(LU_NB.min(max_dim.max(1)))),
            vec_work2: Vec::with_capacity(max_dim),
            wy_v: Vec::with_capacity(max_rows.saturating_mul(QR_NB)),
            wy_v_t: Vec::with_capacity(QR_NB.saturating_mul(max_rows)),
            wy_t: Vec::with_capacity(QR_NB * QR_NB),
            wy_w: Vec::with_capacity(QR_NB.saturating_mul(max_cols)),
            wy_tau: Vec::with_capacity(QR_NB),
        }
    }
}

/// Cache-blocked, 4x4 register-tiled general matrix multiply-accumulate:
/// `C[0..m, 0..n] += alpha * A[0..m, 0..k] * B[0..k, 0..n]`.
///
/// Packs 4-column strips of each `KC x NC` tile of `B` into `b_pack` for
/// unit-stride L1d streaming and exposes 16 independent scalar accumulators
/// (4 AVX2 / 8 NEON vector lanes) inside the innermost `k` loop.
#[allow(clippy::too_many_arguments)]
fn gemm_blocked_add(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    b_pack: &mut Vec<f64>,
) {
    if m == 0 || n == 0 || k == 0 || alpha == 0.0 {
        return;
    }

    for j0 in (0..n).step_by(GEMM_NC) {
        let jb = (n - j0).min(GEMM_NC);
        let jb4 = jb & !3;

        for k0 in (0..k).step_by(GEMM_KC) {
            let kb = (k - k0).min(GEMM_KC);

            // Pack B[k0..k0+kb, j0..j0+jb4] in contiguous 4-column micro-panels.
            let pack_len = kb * jb4;
            if b_pack.len() < pack_len {
                b_pack.resize(pack_len, 0.0);
            }
            let mut dst = 0_usize;
            for jp in (0..jb4).step_by(4) {
                let col = j0 + jp;
                for p in 0..kb {
                    let src = (k0 + p) * ldb + col;
                    b_pack[dst] = b[src];
                    b_pack[dst + 1] = b[src + 1];
                    b_pack[dst + 2] = b[src + 2];
                    b_pack[dst + 3] = b[src + 3];
                    dst += 4;
                }
            }

            for i0 in (0..m).step_by(GEMM_MC) {
                let ib = (m - i0).min(GEMM_MC);
                let ib4 = ib & !3;

                // 4x4 register-tiled micro-kernel over aligned row/col strips.
                for ir in (0..ib4).step_by(4) {
                    let r0 = i0 + ir;
                    let r1 = r0 + 1;
                    let r2 = r0 + 2;
                    let r3 = r0 + 3;
                    let a0_s = &a[r0 * lda + k0..r0 * lda + k0 + kb];
                    let a1_s = &a[r1 * lda + k0..r1 * lda + k0 + kb];
                    let a2_s = &a[r2 * lda + k0..r2 * lda + k0 + kb];
                    let a3_s = &a[r3 * lda + k0..r3 * lda + k0 + kb];

                    for jp_idx in 0..(jb4 / 4) {
                        let col = j0 + jp_idx * 4;
                        let bp = &b_pack[jp_idx * kb * 4..(jp_idx + 1) * kb * 4];
                        let (bp_chunks, _) = bp.as_chunks::<4>();

                        let (mut c00, mut c01, mut c02, mut c03) = (0.0, 0.0, 0.0, 0.0);
                        let (mut c10, mut c11, mut c12, mut c13) = (0.0, 0.0, 0.0, 0.0);
                        let (mut c20, mut c21, mut c22, mut c23) = (0.0, 0.0, 0.0, 0.0);
                        let (mut c30, mut c31, mut c32, mut c33) = (0.0, 0.0, 0.0, 0.0);

                        for ((((bv, &a0), &a1), &a2), &a3) in bp_chunks
                            .iter()
                            .zip(a0_s.iter())
                            .zip(a1_s.iter())
                            .zip(a2_s.iter())
                            .zip(a3_s.iter())
                        {
                            let b0 = bv[0];
                            let b1 = bv[1];
                            let b2 = bv[2];
                            let b3 = bv[3];

                            c00 += a0 * b0;
                            c01 += a0 * b1;
                            c02 += a0 * b2;
                            c03 += a0 * b3;

                            c10 += a1 * b0;
                            c11 += a1 * b1;
                            c12 += a1 * b2;
                            c13 += a1 * b3;

                            c20 += a2 * b0;
                            c21 += a2 * b1;
                            c22 += a2 * b2;
                            c23 += a2 * b3;

                            c30 += a3 * b0;
                            c31 += a3 * b1;
                            c32 += a3 * b2;
                            c33 += a3 * b3;
                        }

                        let o0 = r0 * ldc + col;
                        c[o0] += alpha * c00;
                        c[o0 + 1] += alpha * c01;
                        c[o0 + 2] += alpha * c02;
                        c[o0 + 3] += alpha * c03;

                        let o1 = r1 * ldc + col;
                        c[o1] += alpha * c10;
                        c[o1 + 1] += alpha * c11;
                        c[o1 + 2] += alpha * c12;
                        c[o1 + 3] += alpha * c13;

                        let o2 = r2 * ldc + col;
                        c[o2] += alpha * c20;
                        c[o2 + 1] += alpha * c21;
                        c[o2 + 2] += alpha * c22;
                        c[o2 + 3] += alpha * c23;

                        let o3 = r3 * ldc + col;
                        c[o3] += alpha * c30;
                        c[o3 + 1] += alpha * c31;
                        c[o3 + 2] += alpha * c32;
                        c[o3 + 3] += alpha * c33;
                    }

                    // Remainder columns jb4..jb for rows r0..r3.
                    for j in (j0 + jb4)..(j0 + jb) {
                        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                        for p in 0..kb {
                            let bv = b[(k0 + p) * ldb + j];
                            s0 += a0_s[p] * bv;
                            s1 += a1_s[p] * bv;
                            s2 += a2_s[p] * bv;
                            s3 += a3_s[p] * bv;
                        }
                        c[r0 * ldc + j] += alpha * s0;
                        c[r1 * ldc + j] += alpha * s1;
                        c[r2 * ldc + j] += alpha * s2;
                        c[r3 * ldc + j] += alpha * s3;
                    }
                }

                // Remainder rows ib4..ib.
                for r in (i0 + ib4)..(i0 + ib) {
                    let a_s = &a[r * lda + k0..r * lda + k0 + kb];
                    for jp_idx in 0..(jb4 / 4) {
                        let col = j0 + jp_idx * 4;
                        let bp = &b_pack[jp_idx * kb * 4..(jp_idx + 1) * kb * 4];
                        let (bp_chunks, _) = bp.as_chunks::<4>();
                        let (mut c0, mut c1, mut c2, mut c3) = (0.0, 0.0, 0.0, 0.0);
                        for (bv, &av) in bp_chunks.iter().zip(a_s.iter()) {
                            c0 += av * bv[0];
                            c1 += av * bv[1];
                            c2 += av * bv[2];
                            c3 += av * bv[3];
                        }
                        let o = r * ldc + col;
                        c[o] += alpha * c0;
                        c[o + 1] += alpha * c1;
                        c[o + 2] += alpha * c2;
                        c[o + 3] += alpha * c3;
                    }
                    for j in (j0 + jb4)..(j0 + jb) {
                        let mut s = 0.0;
                        for (p, &av) in a_s.iter().enumerate() {
                            s += av * b[(k0 + p) * ldb + j];
                        }
                        c[r * ldc + j] += alpha * s;
                    }
                }
            }
        }
    }
}

/// Blocked symmetric rank-k lower-triangular update for Cholesky factorization:
/// `L[j1..n, j1..n] -= L[j1..n, j0..j0+jb] * L[j1..n, j0..j0+jb]^T` (for `i >= j`).
fn syrk_lower_blocked_sub(l: &mut [f64], n: usize, j0: usize, jb: usize, j1: usize) {
    const TILE: usize = 64;
    for i_blk in (j1..n).step_by(TILE) {
        let i_end = (i_blk + TILE).min(n);
        for j_blk in (j1..=i_blk).step_by(TILE) {
            let j_end = (j_blk + TILE).min(n);
            if j_blk < i_blk {
                // Strictly below diagonal: full rectangular 4x4 register-tiled A * B^T update.
                let ib = i_end - i_blk;
                let jb_t = j_end - j_blk;
                let ib4 = ib & !3;
                let jb4 = jb_t & !3;

                for ir in (0..ib4).step_by(4) {
                    let r0 = i_blk + ir;
                    let r1 = r0 + 1;
                    let r2 = r0 + 2;
                    let r3 = r0 + 3;
                    for jc in (0..jb4).step_by(4) {
                        let c0 = j_blk + jc;
                        let c1 = c0 + 1;
                        let c2 = c0 + 2;
                        let c3 = c0 + 3;

                        let (mut s00, mut s01, mut s02, mut s03) = (0.0, 0.0, 0.0, 0.0);
                        let (mut s10, mut s11, mut s12, mut s13) = (0.0, 0.0, 0.0, 0.0);
                        let (mut s20, mut s21, mut s22, mut s23) = (0.0, 0.0, 0.0, 0.0);
                        let (mut s30, mut s31, mut s32, mut s33) = (0.0, 0.0, 0.0, 0.0);

                        let a0_base = r0 * n + j0;
                        let a1_base = r1 * n + j0;
                        let a2_base = r2 * n + j0;
                        let a3_base = r3 * n + j0;
                        let b0_base = c0 * n + j0;
                        let b1_base = c1 * n + j0;
                        let b2_base = c2 * n + j0;
                        let b3_base = c3 * n + j0;

                        for p in 0..jb {
                            let a0 = l[a0_base + p];
                            let a1 = l[a1_base + p];
                            let a2 = l[a2_base + p];
                            let a3 = l[a3_base + p];
                            let b0 = l[b0_base + p];
                            let b1 = l[b1_base + p];
                            let b2 = l[b2_base + p];
                            let b3 = l[b3_base + p];

                            s00 += a0 * b0;
                            s01 += a0 * b1;
                            s02 += a0 * b2;
                            s03 += a0 * b3;

                            s10 += a1 * b0;
                            s11 += a1 * b1;
                            s12 += a1 * b2;
                            s13 += a1 * b3;

                            s20 += a2 * b0;
                            s21 += a2 * b1;
                            s22 += a2 * b2;
                            s23 += a2 * b3;

                            s30 += a3 * b0;
                            s31 += a3 * b1;
                            s32 += a3 * b2;
                            s33 += a3 * b3;
                        }

                        l[r0 * n + c0] -= s00;
                        l[r0 * n + c1] -= s01;
                        l[r0 * n + c2] -= s02;
                        l[r0 * n + c3] -= s03;

                        l[r1 * n + c0] -= s10;
                        l[r1 * n + c1] -= s11;
                        l[r1 * n + c2] -= s12;
                        l[r1 * n + c3] -= s13;

                        l[r2 * n + c0] -= s20;
                        l[r2 * n + c1] -= s21;
                        l[r2 * n + c2] -= s22;
                        l[r2 * n + c3] -= s23;

                        l[r3 * n + c0] -= s30;
                        l[r3 * n + c1] -= s31;
                        l[r3 * n + c2] -= s32;
                        l[r3 * n + c3] -= s33;
                    }
                    for j in (j_blk + jb4)..j_end {
                        let b_base = j * n + j0;
                        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                        let a0_base = r0 * n + j0;
                        let a1_base = r1 * n + j0;
                        let a2_base = r2 * n + j0;
                        let a3_base = r3 * n + j0;
                        for p in 0..jb {
                            let bp = l[b_base + p];
                            s0 += l[a0_base + p] * bp;
                            s1 += l[a1_base + p] * bp;
                            s2 += l[a2_base + p] * bp;
                            s3 += l[a3_base + p] * bp;
                        }
                        l[r0 * n + j] -= s0;
                        l[r1 * n + j] -= s1;
                        l[r2 * n + j] -= s2;
                        l[r3 * n + j] -= s3;
                    }
                }
                for i in (i_blk + ib4)..i_end {
                    for j in j_blk..j_end {
                        let d = dot_raw_unrolled4(
                            &l[i * n + j0..i * n + j0 + jb],
                            &l[j * n + j0..j * n + j0 + jb],
                        );
                        l[i * n + j] -= d;
                    }
                }
            } else {
                // Diagonal tile: update lower triangle (i >= j) only.
                for i in i_blk..i_end {
                    for j in j_blk..=i {
                        let d = dot_raw_unrolled4(
                            &l[i * n + j0..i * n + j0 + jb],
                            &l[j * n + j0..j * n + j0 + jb],
                        );
                        l[i * n + j] -= d;
                    }
                }
            }
        }
    }
}

impl DenseMatrix {
    /// Allocates a zero-filled `nrows x ncols` matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> Result<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| WindsolarError::InvalidInput {
                field: "dimensions",
                reason: "matrix dimensions overflow usize".to_string(),
            })?;
        Ok(Self {
            nrows,
            ncols,
            data: vec![0.0; len],
        })
    }

    /// Allocates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        Ok(m)
    }

    /// Wraps an existing row-major `Vec<f64>` after verifying its length and finiteness.
    pub fn from_vec(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = nrows
            .checked_mul(ncols)
            .ok_or_else(|| WindsolarError::InvalidInput {
                field: "dimensions",
                reason: "matrix dimensions overflow usize".to_string(),
            })?;
        if data.len() != expected {
            return Err(WindsolarError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: "DenseMatrix::from_vec",
            });
        }
        check_slice_finite("matrix_data", &data)?;
        Ok(Self { nrows, ncols, data })
    }

    /// Number of rows.
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Checked element lookup at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.nrows || col >= self.ncols {
            return Err(WindsolarError::InvalidInput {
                field: "index",
                reason: format!(
                    "index ({row}, {col}) out of bounds for {}x{} matrix",
                    self.nrows, self.ncols
                ),
            });
        }
        Ok(self.data[row * self.ncols + col])
    }

    /// Checked mutable element assignment at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        check_finite("matrix_value", value)?;
        if row >= self.nrows || col >= self.ncols {
            return Err(WindsolarError::InvalidInput {
                field: "index",
                reason: format!(
                    "index ({row}, {col}) out of bounds for {}x{} matrix",
                    self.nrows, self.ncols
                ),
            });
        }
        self.data[row * self.ncols + col] = value;
        Ok(())
    }

    /// Immutable view of the backing row-major buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns the matrix transpose $A^T$ using L1d cache-blocked 32x32 tiles above threshold.
    pub fn transpose(&self) -> Result<Self> {
        let mut out = Self::zeros(self.ncols, self.nrows)?;
        if self.nrows > DENSE_BLOCK_THRESHOLD || self.ncols > DENSE_BLOCK_THRESHOLD {
            const TILE: usize = 32;
            for r0 in (0..self.nrows).step_by(TILE) {
                let r_end = (r0 + TILE).min(self.nrows);
                for c0 in (0..self.ncols).step_by(TILE) {
                    let c_end = (c0 + TILE).min(self.ncols);
                    for r in r0..r_end {
                        let src_row = r * self.ncols;
                        for c in c0..c_end {
                            out.data[c * self.nrows + r] = self.data[src_row + c];
                        }
                    }
                }
            }
        } else {
            for r in 0..self.nrows {
                for c in 0..self.ncols {
                    out.data[c * self.nrows + r] = self.data[r * self.ncols + c];
                }
            }
        }
        Ok(out)
    }

    /// Matrix-vector product $y = A x$ written into a pre-allocated slice `out`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.ncols {
            return Err(WindsolarError::DimensionMismatch {
                expected: self.ncols,
                actual: x.len(),
                context: "DenseMatrix::matvec_into (x)",
            });
        }
        if out.len() != self.nrows {
            return Err(WindsolarError::DimensionMismatch {
                expected: self.nrows,
                actual: out.len(),
                context: "DenseMatrix::matvec_into (out)",
            });
        }
        check_slice_finite("x", x)?;
        for (r, out_r) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.ncols..(r + 1) * self.ncols];
            *out_r = dot_raw_unrolled4(row, x);
        }
        Ok(())
    }

    /// Matrix-vector product $y = A x$ using 4x-unrolled pairwise dot products.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0; self.nrows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Dense matrix-matrix product $C = A B$ written into a pre-allocated `out`
    /// matrix using `scratch`, automatically dispatching to a cache-blocked 4x4
    /// register-tiled GEMM whenever any dimension exceeds 64.
    pub fn matmul_into_with_scratch(
        &self,
        rhs: &Self,
        out: &mut Self,
        scratch: &mut LinalgScratch,
    ) -> Result<()> {
        if self.ncols != rhs.nrows {
            return Err(WindsolarError::DimensionMismatch {
                expected: self.ncols,
                actual: rhs.nrows,
                context: "DenseMatrix::matmul",
            });
        }
        let expected_len =
            self.nrows
                .checked_mul(rhs.ncols)
                .ok_or_else(|| WindsolarError::InvalidInput {
                    field: "dimensions",
                    reason: "matrix dimensions overflow usize".to_string(),
                })?;
        out.nrows = self.nrows;
        out.ncols = rhs.ncols;
        out.data.clear();
        out.data.resize(expected_len, 0.0);

        if self.nrows > DENSE_BLOCK_THRESHOLD
            || self.ncols > DENSE_BLOCK_THRESHOLD
            || rhs.ncols > DENSE_BLOCK_THRESHOLD
        {
            gemm_blocked_add(
                self.nrows,
                rhs.ncols,
                self.ncols,
                1.0,
                &self.data,
                self.ncols,
                &rhs.data,
                rhs.ncols,
                &mut out.data,
                rhs.ncols,
                &mut scratch.b_pack,
            );
        } else {
            for i in 0..self.nrows {
                for k in 0..self.ncols {
                    let a_ik = self.data[i * self.ncols + k];
                    if a_ik == 0.0 {
                        continue;
                    }
                    let rhs_row = &rhs.data[k * rhs.ncols..(k + 1) * rhs.ncols];
                    let out_row = &mut out.data[i * rhs.ncols..(i + 1) * rhs.ncols];
                    axpy_raw_unrolled4(out_row, a_ik, rhs_row);
                }
            }
        }
        Ok(())
    }

    /// Dense matrix-matrix product $C = A B$ using 4x-unrolled row-major DAXPY sweeps
    /// for small matrices ($\le 64$) and cache-blocked 4x4 register-tiled GEMM
    /// whenever any dimension exceeds 64.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let mut out = Self::zeros(self.nrows, rhs.ncols)?;
        let mut scratch = LinalgScratch::new();
        self.matmul_into_with_scratch(rhs, &mut out, &mut scratch)?;
        Ok(out)
    }
}

/// Configuration for safeguarded Newton-Raphson nonlinear solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonConfig {
    /// Maximum number of Newton iterations permitted.
    pub max_iter: usize,
    /// Convergence tolerance on relative parameter step size.
    pub tol_step: f64,
    /// Convergence tolerance on absolute score/gradient residual.
    pub tol_grad: f64,
    /// Minimum damping/backtracking factor before falling back to bisection.
    pub damping_min: f64,
}

impl Default for NewtonConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol_step: 1e-13,
            tol_grad: 1e-13,
            damping_min: 1e-6,
        }
    }
}

/// Boundary condition specification for $C^2$ cubic spline interpolation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SplineBoundary {
    /// Natural cubic spline: $S''(x_0) = S''(x_m) = 0$.
    Natural,
    /// Clamped cubic spline with prescribed endpoint first derivatives.
    Clamped {
        /// First derivative $S'(x_0)$ at the left endpoint.
        left_slope: f64,
        /// First derivative $S'(x_m)$ at the right endpoint.
        right_slope: f64,
    },
    /// Not-a-knot cubic spline enforcing $C^3$ continuity at $x_1$ and $x_{m-1}$.
    NotAKnot,
}

/// Piecewise $C^2$ cubic spline defined over strictly increasing knots.
///
/// On each subinterval $[x_j, x_{j+1}]$ with $\Delta = x - x_j$:
/// $S_j(x) = a_j + b_j \Delta + c_j \Delta^2 + d_j \Delta^3$.
#[derive(Debug, Clone, PartialEq)]
pub struct CubicSpline {
    /// Strictly increasing knot abscissae $x_0 < x_1 < \dots < x_m$.
    pub knots_x: Vec<f64>,
    /// Constant coefficients $a_j = y_j$ (length $m$).
    pub coeff_a: Vec<f64>,
    /// Linear coefficients $b_j$ (length $m$).
    pub coeff_b: Vec<f64>,
    /// Quadratic coefficients $c_j = M_j / 2$ (length $m$).
    pub coeff_c: Vec<f64>,
    /// Cubic coefficients $d_j = (M_{j+1} - M_j) / (6 h_j)$ (length $m$).
    pub coeff_d: Vec<f64>,
    /// Boundary condition used during construction.
    pub boundary: SplineBoundary,
}

impl CubicSpline {
    /// Fits a $C^2$ cubic spline through knots `(x, y)` under `boundary`.
    pub fn fit(x: &[f64], y: &[f64], boundary: SplineBoundary) -> Result<Self> {
        if x.len() != y.len() {
            return Err(WindsolarError::DimensionMismatch {
                expected: x.len(),
                actual: y.len(),
                context: "CubicSpline::fit",
            });
        }
        let n = x.len();
        if n < 3 {
            return Err(WindsolarError::InvalidInput {
                field: "knots",
                reason: format!("cubic spline requires at least 3 knots, got {n}"),
            });
        }
        check_slice_finite("knots_x", x)?;
        check_slice_finite("knots_y", y)?;

        let m = n - 1;
        let mut h = Vec::with_capacity(m);
        for j in 0..m {
            let diff = x[j + 1] - x[j];
            if diff <= 0.0 {
                return Err(WindsolarError::NotMonotonic {
                    context: "CubicSpline::fit",
                    index: j + 1,
                });
            }
            h.push(diff);
        }

        let moments = match boundary {
            SplineBoundary::Natural => {
                // Solve reduced (m-1) x (m-1) strictly diagonally dominant tridiagonal system
                // for M_1 .. M_{m-1} with M_0 = M_m = 0.
                let k = m - 1;
                let mut lower = Vec::with_capacity(k.saturating_sub(1));
                let mut diag = Vec::with_capacity(k);
                let mut upper = Vec::with_capacity(k.saturating_sub(1));
                let mut rhs = Vec::with_capacity(k);
                for j in 1..m {
                    if j > 1 {
                        lower.push(h[j - 1]);
                    }
                    diag.push(2.0 * (h[j - 1] + h[j]));
                    if j < m - 1 {
                        upper.push(h[j]);
                    }
                    let slope_r = (y[j + 1] - y[j]) / h[j];
                    let slope_l = (y[j] - y[j - 1]) / h[j - 1];
                    rhs.push(6.0 * (slope_r - slope_l));
                }
                let inner = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
                let mut all_m = vec![0.0; n];
                all_m[1..m].copy_from_slice(&inner);
                all_m
            }
            SplineBoundary::Clamped {
                left_slope,
                right_slope,
            } => {
                check_finite("left_slope", left_slope)?;
                check_finite("right_slope", right_slope)?;
                let mut lower = vec![0.0; m];
                let mut diag = vec![0.0; n];
                let mut upper = vec![0.0; m];
                let mut rhs = vec![0.0; n];

                diag[0] = 2.0 * h[0];
                upper[0] = h[0];
                rhs[0] = 6.0 * ((y[1] - y[0]) / h[0] - left_slope);

                for j in 1..m {
                    lower[j - 1] = h[j - 1];
                    diag[j] = 2.0 * (h[j - 1] + h[j]);
                    upper[j] = h[j];
                    rhs[j] = 6.0 * ((y[j + 1] - y[j]) / h[j] - (y[j] - y[j - 1]) / h[j - 1]);
                }

                lower[m - 1] = h[m - 1];
                diag[m] = 2.0 * h[m - 1];
                rhs[m] = 6.0 * (right_slope - (y[m] - y[m - 1]) / h[m - 1]);

                solve_tridiagonal(&lower, &diag, &upper, &rhs)?
            }
            SplineBoundary::NotAKnot => {
                if n < 4 {
                    return Err(WindsolarError::InvalidInput {
                        field: "knots",
                        reason: format!(
                            "not-a-knot cubic spline requires at least 4 knots, got {n}"
                        ),
                    });
                }
                // Build dense n x n system and solve via scaled partial-pivoting LU.
                // Row 0: h_1 M_0 - (h_0 + h_1) M_1 + h_0 M_2 = 0
                // Rows 1..m-1: standard C^2 continuity equations
                // Row m: h_{m-1} M_{m-2} - (h_{m-2} + h_{m-1}) M_{m-1} + h_{m-2} M_m = 0
                let mut a = DenseMatrix::zeros(n, n)?;
                let mut rhs = vec![0.0; n];

                a.set(0, 0, h[1])?;
                a.set(0, 1, -(h[0] + h[1]))?;
                a.set(0, 2, h[0])?;

                for j in 1..m {
                    a.set(j, j - 1, h[j - 1])?;
                    a.set(j, j, 2.0 * (h[j - 1] + h[j]))?;
                    a.set(j, j + 1, h[j])?;
                    rhs[j] = 6.0 * ((y[j + 1] - y[j]) / h[j] - (y[j] - y[j - 1]) / h[j - 1]);
                }

                a.set(m, m - 2, h[m - 1])?;
                a.set(m, m - 1, -(h[m - 2] + h[m - 1]))?;
                a.set(m, m, h[m - 2])?;

                lu_solve(&a, &rhs)?
            }
        };

        let mut coeff_a = Vec::with_capacity(m);
        let mut coeff_b = Vec::with_capacity(m);
        let mut coeff_c = Vec::with_capacity(m);
        let mut coeff_d = Vec::with_capacity(m);

        for j in 0..m {
            let hj = h[j];
            let mj = moments[j];
            let mj1 = moments[j + 1];
            coeff_a.push(y[j]);
            coeff_b.push((y[j + 1] - y[j]) / hj - (hj / 6.0) * (2.0 * mj + mj1));
            coeff_c.push(0.5 * mj);
            coeff_d.push((mj1 - mj) / (6.0 * hj));
        }

        Ok(Self {
            knots_x: x.to_vec(),
            coeff_a,
            coeff_b,
            coeff_c,
            coeff_d,
            boundary,
        })
    }

    /// Locates the interval index `j in 0..m` for `x` via binary search.
    #[inline]
    fn interval_index(&self, x: f64) -> usize {
        let m = self.coeff_a.len();
        if x <= self.knots_x[0] {
            return 0;
        }
        if x >= self.knots_x[m] {
            return m - 1;
        }
        let pos = self.knots_x.partition_point(|&k| k <= x);
        pos.saturating_sub(1).min(m - 1)
    }

    /// Fast unchecked spline evaluation for pre-validated non-empty splines and finite `x`.
    #[inline]
    pub(crate) fn eval_unchecked(&self, x: f64) -> f64 {
        let j = self.interval_index(x);
        let dx = x - self.knots_x[j];
        self.coeff_a[j] + dx * (self.coeff_b[j] + dx * (self.coeff_c[j] + dx * self.coeff_d[j]))
    }

    /// Validates internal knot/coefficient array invariants against manual struct construction.
    fn check_invariants(&self, context: &'static str) -> Result<usize> {
        let m = self.coeff_a.len();
        if m == 0 {
            return Err(WindsolarError::EmptySeries { context });
        }
        if self.knots_x.len() != m + 1 {
            return Err(WindsolarError::DimensionMismatch {
                expected: m + 1,
                actual: self.knots_x.len(),
                context,
            });
        }
        if self.coeff_b.len() != m || self.coeff_c.len() != m || self.coeff_d.len() != m {
            return Err(WindsolarError::DimensionMismatch {
                expected: m,
                actual: self
                    .coeff_b
                    .len()
                    .min(self.coeff_c.len())
                    .min(self.coeff_d.len()),
                context,
            });
        }
        Ok(m)
    }

    /// Evaluates the fitted spline $S(x)$ via binary knot search and Horner's method.
    pub fn eval(&self, x: f64) -> Result<f64> {
        check_finite("x", x)?;
        let _ = self.check_invariants("CubicSpline::eval")?;
        Ok(self.eval_unchecked(x))
    }

    /// Evaluates the first derivative $S'(x)$ at `x`.
    pub fn eval_derivative(&self, x: f64) -> Result<f64> {
        check_finite("x", x)?;
        let _ = self.check_invariants("CubicSpline::eval_derivative")?;
        let j = self.interval_index(x);
        let dx = x - self.knots_x[j];
        let deriv = self.coeff_b[j] + dx * (2.0 * self.coeff_c[j] + dx * 3.0 * self.coeff_d[j]);
        Ok(deriv)
    }

    /// Evaluates the second derivative $S''(x)$ at `x`.
    pub fn eval_second_derivative(&self, x: f64) -> Result<f64> {
        check_finite("x", x)?;
        let _ = self.check_invariants("CubicSpline::eval_second_derivative")?;
        let j = self.interval_index(x);
        let dx = x - self.knots_x[j];
        Ok(2.0 * self.coeff_c[j] + 6.0 * self.coeff_d[j] * dx)
    }
}

/// Solves a dense square linear system $A x = b$ via LU factorization with
/// scaled partial pivoting using reusable `scratch` buffers (zero inner allocations)
/// and right-looking cache-blocked Schur-complement updates when $n > 64$.
pub fn lu_solve_with_scratch(
    a: &DenseMatrix,
    b: &[f64],
    scratch: &mut LinalgScratch,
) -> Result<Vec<f64>> {
    let n = a.nrows();
    if n == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "linalg::lu_solve",
        });
    }
    if n != a.ncols() {
        return Err(WindsolarError::DimensionMismatch {
            expected: n,
            actual: a.ncols(),
            context: "linalg::lu_solve (square matrix required)",
        });
    }
    if b.len() != n {
        return Err(WindsolarError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "linalg::lu_solve",
        });
    }
    check_slice_finite("b", b)?;

    scratch.a_work.clear();
    scratch.a_work.extend_from_slice(&a.data);
    let lu = &mut scratch.a_work;

    scratch.scale.resize(n, 0.0);
    let scale = &mut scratch.scale;
    for (i, s_slot) in scale.iter_mut().enumerate().take(n) {
        let mut row_max = 0.0_f64;
        for &val in &lu[i * n..(i + 1) * n] {
            row_max = row_max.max(val.abs());
        }
        if row_max == 0.0 {
            return Err(WindsolarError::SingularMatrix {
                context: "linalg::lu_solve",
            });
        }
        *s_slot = row_max;
    }

    scratch.perm.clear();
    scratch.perm.extend(0..n);
    let perm = &mut scratch.perm;

    if n <= DENSE_BLOCK_THRESHOLD {
        scratch.vec_work1.resize(n, 0.0);
        let pivot_tail = &mut scratch.vec_work1;
        for k in 0..n {
            let mut best_row = k;
            let mut best_ratio = -1.0_f64;
            for (i, &p_i) in perm.iter().enumerate().skip(k) {
                let ratio = lu[p_i * n + k].abs() / scale[p_i];
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_row = i;
                }
            }
            if best_ratio <= 1e-15 {
                return Err(WindsolarError::SingularMatrix {
                    context: "linalg::lu_solve",
                });
            }
            perm.swap(k, best_row);
            let pk = perm[k];
            let pivot = lu[pk * n + k];
            let tail_len = n - (k + 1);
            if tail_len > 0 {
                pivot_tail[..tail_len].copy_from_slice(&lu[pk * n + k + 1..pk * n + n]);
            }

            for &pi in perm.iter().skip(k + 1) {
                let factor = lu[pi * n + k] / pivot;
                lu[pi * n + k] = factor;
                if tail_len > 0 && factor != 0.0 {
                    axpy_raw_unrolled4(
                        &mut lu[pi * n + k + 1..pi * n + n],
                        -factor,
                        &pivot_tail[..tail_len],
                    );
                }
            }
        }

        // Forward substitution: L y = P b
        scratch.rhs_work.resize(n, 0.0);
        let y = &mut scratch.rhs_work;
        for i in 0..n {
            let pi = perm[i];
            let dot = dot_raw_unrolled4(&lu[pi * n..pi * n + i], &y[..i]);
            y[i] = b[pi] - dot;
        }

        // Backward substitution: U x = y
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let pi = perm[i];
            let dot = dot_raw_unrolled4(&lu[pi * n + i + 1..pi * n + n], &x[i + 1..n]);
            let sum = y[i] - dot;
            let diag = lu[pi * n + i];
            if diag.abs() <= 1e-15 * scale[pi] {
                return Err(WindsolarError::SingularMatrix {
                    context: "linalg::lu_solve",
                });
            }
            x[i] = sum / diag;
        }
        return Ok(x);
    }

    // Right-looking cache-blocked LU with physical row swaps for contiguous TRSM + GEMM.
    for k0 in (0..n).step_by(LU_NB) {
        let kb = (n - k0).min(LU_NB);
        let k1 = k0 + kb;

        // 1. Panel factorization of columns k0..k1 over rows k0..n.
        for k in k0..k1 {
            let mut best_row = k;
            let mut best_ratio = -1.0_f64;
            for (i, &s_i) in scale.iter().enumerate().take(n).skip(k) {
                let ratio = lu[i * n + k].abs() / s_i;
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_row = i;
                }
            }
            if best_ratio <= 1e-15 {
                return Err(WindsolarError::SingularMatrix {
                    context: "linalg::lu_solve",
                });
            }
            if best_row != k {
                perm.swap(k, best_row);
                scale.swap(k, best_row);
                let (top, bot) = lu.split_at_mut(best_row * n);
                top[k * n..(k + 1) * n].swap_with_slice(&mut bot[..n]);
            }
            let pivot = lu[k * n + k];
            let panel_tail = k1 - (k + 1);
            if panel_tail > 0 {
                scratch.vec_work2.resize(panel_tail, 0.0);
                scratch.vec_work2[..panel_tail].copy_from_slice(&lu[k * n + k + 1..k * n + k1]);
            }
            for i in (k + 1)..n {
                let factor = lu[i * n + k] / pivot;
                lu[i * n + k] = factor;
                if panel_tail > 0 && factor != 0.0 {
                    axpy_raw_unrolled4(
                        &mut lu[i * n + k + 1..i * n + k1],
                        -factor,
                        &scratch.vec_work2[..panel_tail],
                    );
                }
            }
        }

        if k1 < n {
            // 2. Triangular solve U12 = L11^{-1} A12 on rows k0..k1, cols k1..n.
            let trail = n - k1;
            for i in (k0 + 1)..k1 {
                let (top, bot) = lu.split_at_mut(i * n);
                let (bot_left, dst_row) = bot[..n].split_at_mut(k1);
                for p in k0..i {
                    let l_ip = bot_left[p];
                    if l_ip != 0.0 {
                        axpy_raw_unrolled4(dst_row, -l_ip, &top[p * n + k1..p * n + n]);
                    }
                }
            }

            // 3. Blocked Schur complement update: A22 -= L21 * U12 via 4x4 register-tiled GEMM.
            let l21_len = trail * kb;
            if scratch.vec_work1.len() < l21_len {
                scratch.vec_work1.resize(l21_len, 0.0);
            }
            let (top, bot) = lu.split_at_mut(k1 * n);
            for r in 0..trail {
                scratch.vec_work1[r * kb..(r + 1) * kb]
                    .copy_from_slice(&bot[r * n + k0..r * n + k1]);
            }
            gemm_blocked_add(
                trail,
                trail,
                kb,
                -1.0,
                &scratch.vec_work1[..l21_len],
                kb,
                &top[k0 * n + k1..],
                n,
                &mut bot[k1..],
                n,
                &mut scratch.b_pack,
            );
        }
    }

    // Forward substitution: L y = P b (rows are physically permuted in `lu`).
    scratch.rhs_work.resize(n, 0.0);
    let y = &mut scratch.rhs_work;
    for i in 0..n {
        let dot = dot_raw_unrolled4(&lu[i * n..i * n + i], &y[..i]);
        y[i] = b[perm[i]] - dot;
    }

    // Backward substitution: U x = y.
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let dot = dot_raw_unrolled4(&lu[i * n + i + 1..i * n + n], &x[i + 1..n]);
        let sum = y[i] - dot;
        let diag = lu[i * n + i];
        if diag.abs() <= 1e-15 * scale[i] {
            return Err(WindsolarError::SingularMatrix {
                context: "linalg::lu_solve",
            });
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Solves a dense square linear system $A x = b$ via LU factorization with
/// scaled partial pivoting (cache-blocked for $n > 64$).
pub fn lu_solve(a: &DenseMatrix, b: &[f64]) -> Result<Vec<f64>> {
    let mut scratch = LinalgScratch::new();
    lu_solve_with_scratch(a, b, &mut scratch)
}

/// Computes the lower-triangular Cholesky factor $L$ of a symmetric positive-definite
/// matrix $A = L L^T$ directly into `out`, automatically using right-looking
/// cache-blocked `DPOTRF` (`NB = 64`) when $n > 64$.
pub fn cholesky_decompose_into(a: &DenseMatrix, out: &mut DenseMatrix) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "linalg::cholesky_decompose",
        });
    }
    if n != a.ncols() {
        return Err(WindsolarError::DimensionMismatch {
            expected: n,
            actual: a.ncols(),
            context: "linalg::cholesky_decompose",
        });
    }
    // Verify symmetry before factoring so asymmetric inputs never silently produce wrong solutions.
    for i in 0..n {
        for j in (i + 1)..n {
            let a_ij = a.data[i * n + j];
            let a_ji = a.data[j * n + i];
            let diff = (a_ij - a_ji).abs();
            if diff > 1e-8 * (1.0 + a_ij.abs().max(a_ji.abs())) {
                return Err(WindsolarError::InvalidInput {
                    field: "matrix",
                    reason: format!(
                        "cholesky requires a symmetric matrix (asymmetry at ({i}, {j}))"
                    ),
                });
            }
        }
    }

    out.nrows = n;
    out.ncols = n;
    out.data.clear();
    out.data.resize(n * n, 0.0);

    if n <= DENSE_BLOCK_THRESHOLD {
        for i in 0..n {
            for j in 0..=i {
                let dot =
                    dot_raw_unrolled4(&out.data[i * n..i * n + j], &out.data[j * n..j * n + j]);
                if i == j {
                    let diag_sq = a.data[i * n + i] - dot;
                    if diag_sq <= 0.0 || !diag_sq.is_finite() {
                        return Err(WindsolarError::SingularMatrix {
                            context: "linalg::cholesky_decompose (matrix not SPD)",
                        });
                    }
                    out.data[i * n + j] = diag_sq.sqrt();
                } else {
                    let sym_entry = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
                    out.data[i * n + j] = (sym_entry - dot) / out.data[j * n + j];
                }
            }
        }
        return Ok(());
    }

    // Seed lower triangle with symmetrized A.
    for i in 0..n {
        out.data[i * n + i] = a.data[i * n + i];
        for j in 0..i {
            out.data[i * n + j] = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
        }
    }

    // Right-looking cache-blocked Cholesky (DPOTRF): diagonal panel + TRSM + blocked SYRK.
    for j0 in (0..n).step_by(CHOL_NB) {
        let jb = (n - j0).min(CHOL_NB);
        let j1 = j0 + jb;

        // 1. Unblocked Cholesky on diagonal jb x jb block L[j0..j1, j0..j1].
        for i in j0..j1 {
            for j in j0..=i {
                let dot = dot_raw_unrolled4(
                    &out.data[i * n + j0..i * n + j],
                    &out.data[j * n + j0..j * n + j],
                );
                if i == j {
                    let diag_sq = out.data[i * n + i] - dot;
                    if diag_sq <= 0.0 || !diag_sq.is_finite() {
                        return Err(WindsolarError::SingularMatrix {
                            context: "linalg::cholesky_decompose (matrix not SPD)",
                        });
                    }
                    out.data[i * n + i] = diag_sq.sqrt();
                } else {
                    out.data[i * n + j] = (out.data[i * n + j] - dot) / out.data[j * n + j];
                }
            }
        }

        if j1 < n {
            // 2. Triangular solve L21 * L11^T = A21 for rows j1..n, cols j0..j1.
            for i in j1..n {
                for j in j0..j1 {
                    let dot = dot_raw_unrolled4(
                        &out.data[i * n + j0..i * n + j],
                        &out.data[j * n + j0..j * n + j],
                    );
                    out.data[i * n + j] = (out.data[i * n + j] - dot) / out.data[j * n + j];
                }
            }

            // 3. Blocked lower-triangular SYRK: A22 -= L21 * L21^T.
            syrk_lower_blocked_sub(&mut out.data, n, j0, jb, j1);
        }
    }
    Ok(())
}

/// Computes the lower-triangular Cholesky factor $L$ of a symmetric positive-definite
/// matrix $A = L L^T$ (cache-blocked for $n > 64$).
pub fn cholesky_decompose(a: &DenseMatrix) -> Result<DenseMatrix> {
    let mut l = DenseMatrix::zeros(0, 0)?;
    cholesky_decompose_into(a, &mut l)?;
    Ok(l)
}

/// Solves a symmetric positive-definite system $A x = b$ using Cholesky factorization
/// with reusable `factor_buf` and `scratch` (zero inner-loop allocations) and
/// contiguous row-oriented backward substitution.
pub fn cholesky_solve_with_scratch(
    a: &DenseMatrix,
    b: &[f64],
    factor_buf: &mut DenseMatrix,
    scratch: &mut LinalgScratch,
) -> Result<Vec<f64>> {
    let n = a.nrows();
    if b.len() != n {
        return Err(WindsolarError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "linalg::cholesky_solve",
        });
    }
    check_slice_finite("b", b)?;
    cholesky_decompose_into(a, factor_buf)?;

    // Solve L y = b using 4x-unrolled dot products.
    scratch.rhs_work.resize(n, 0.0);
    let y = &mut scratch.rhs_work;
    for i in 0..n {
        let dot = dot_raw_unrolled4(&factor_buf.data[i * n..i * n + i], &y[..i]);
        y[i] = (b[i] - dot) / factor_buf.data[i * n + i];
    }

    // Solve L^T x = y via row-oriented contiguous DAXPY sweeps (eliminates strided column reads).
    let mut x = y[..n].to_vec();
    for j in (0..n).rev() {
        let xj = x[j] / factor_buf.data[j * n + j];
        x[j] = xj;
        if j > 0 && xj != 0.0 {
            axpy_raw_unrolled4(&mut x[..j], -xj, &factor_buf.data[j * n..j * n + j]);
        }
    }
    Ok(x)
}

/// Solves a symmetric positive-definite system $A x = b$ using Cholesky factorization.
pub fn cholesky_solve(a: &DenseMatrix, b: &[f64]) -> Result<Vec<f64>> {
    let mut factor_buf = DenseMatrix::zeros(0, 0)?;
    let mut scratch = LinalgScratch::new();
    cholesky_solve_with_scratch(a, b, &mut factor_buf, &mut scratch)
}

/// Solves an overdetermined or square linear least-squares problem $\min_x \|A x - b\|_2$
/// via Householder QR factorization using reusable `scratch` buffers and Compact WY
/// cache-blocked updates (`NB = 32`) whenever $n > 64$.
pub fn qr_least_squares_with_scratch(
    a: &DenseMatrix,
    b: &[f64],
    scratch: &mut LinalgScratch,
) -> Result<Vec<f64>> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "linalg::qr_least_squares",
        });
    }
    if m < n {
        return Err(WindsolarError::InvalidInput {
            field: "matrix",
            reason: format!("QR least squares requires nrows ({m}) >= ncols ({n})"),
        });
    }
    if b.len() != m {
        return Err(WindsolarError::DimensionMismatch {
            expected: m,
            actual: b.len(),
            context: "linalg::qr_least_squares",
        });
    }
    check_slice_finite("b", b)?;

    scratch.a_work.clear();
    scratch.a_work.extend_from_slice(&a.data);
    scratch.rhs_work.clear();
    scratch.rhs_work.extend_from_slice(b);

    let r = &mut scratch.a_work;
    let qty = &mut scratch.rhs_work;

    scratch.scale.resize(n, 0.0);
    let col_scale = &mut scratch.scale;
    for (j, slot) in col_scale.iter_mut().enumerate().take(n) {
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            max_abs = max_abs.max(r[i * n + j].abs());
        }
        if max_abs == 0.0 {
            *slot = 0.0;
        } else {
            let inv = 1.0 / max_abs;
            let mut sq = 0.0_f64;
            for i in 0..m {
                let s = r[i * n + j] * inv;
                sq += s * s;
            }
            *slot = max_abs * sq.sqrt();
        }
    }
    let rank_factor = (m as f64) * 1e-13;
    scratch.vec_work1.resize(m, 0.0);
    scratch.vec_work2.resize(m.max(n), 0.0);

    if n <= DENSE_BLOCK_THRESHOLD {
        // Row-oriented contiguous DAXPY Householder QR for n <= 64.
        let v_work = &mut scratch.vec_work1;
        let w_work = &mut scratch.vec_work2;

        for k in 0..n {
            let len = m - k;
            let mut max_col = 0.0_f64;
            for i in 0..len {
                let val = r[(k + i) * n + k];
                v_work[i] = val;
                max_col = max_col.max(val.abs());
            }
            let norm = if max_col == 0.0 {
                0.0
            } else {
                let inv = 1.0 / max_col;
                let mut sq = 0.0_f64;
                for &val in &v_work[..len] {
                    let s = val * inv;
                    sq += s * s;
                }
                max_col * sq.sqrt()
            };
            if norm <= rank_factor * col_scale[k].max(1e-300) {
                return Err(WindsolarError::SingularMatrix {
                    context: "linalg::qr_least_squares (rank deficient)",
                });
            }
            let x0 = v_work[0];
            let alpha = if x0 >= 0.0 { -norm } else { norm };
            let v0 = x0 - alpha;

            v_work[0] = 1.0;
            let inv_v0 = 1.0 / v0;
            for slot in &mut v_work[1..len] {
                *slot *= inv_v0;
            }
            let v_norm_sq = 1.0 + dot_raw_unrolled4(&v_work[1..len], &v_work[1..len]);
            let beta = 2.0 / v_norm_sq;

            r[k * n + k] = alpha;
            for i in (k + 1)..m {
                r[i * n + k] = 0.0;
            }

            // Apply H = I - beta v v^T to trailing columns R[k..m, k+1..n] via row-major DAXPYs.
            let trail = n - (k + 1);
            if trail > 0 {
                w_work[..trail].fill(0.0);
                for (i, &vi) in v_work[..len].iter().enumerate() {
                    if vi != 0.0 {
                        let row = &r[(k + i) * n + k + 1..(k + i) * n + n];
                        axpy_raw_unrolled4(&mut w_work[..trail], vi, row);
                    }
                }
                for (i, &vi) in v_work[..len].iter().enumerate() {
                    if vi != 0.0 {
                        let row = &mut r[(k + i) * n + k + 1..(k + i) * n + n];
                        axpy_raw_unrolled4(row, -beta * vi, &w_work[..trail]);
                    }
                }
            }

            // Apply to RHS using 4x-unrolled dot & DAXPY.
            let dot_b = dot_raw_unrolled4(&v_work[..len], &qty[k..m]);
            axpy_raw_unrolled4(&mut qty[k..m], -beta * dot_b, &v_work[..len]);
        }
    } else {
        // Compact WY Cache-Blocked Householder QR (LAPACK DGEQRF + DLARFT + DLARFB).
        for k0 in (0..n).step_by(QR_NB) {
            let nb = (n - k0).min(QR_NB);
            let k1 = k0 + nb;
            let panel_rows = m - k0;

            scratch.wy_v.resize(panel_rows * nb, 0.0);
            scratch.wy_v[..panel_rows * nb].fill(0.0);
            scratch.wy_tau.resize(nb, 0.0);

            // 1. Panel Householder QR on R[k0..m, k0..k1] + RHS update.
            for p in 0..nb {
                let k = k0 + p;
                let len = m - k;
                let mut max_col = 0.0_f64;
                for i in 0..len {
                    let val = r[(k + i) * n + k];
                    scratch.vec_work1[i] = val;
                    max_col = max_col.max(val.abs());
                }
                let norm = if max_col == 0.0 {
                    0.0
                } else {
                    let inv = 1.0 / max_col;
                    let mut sq = 0.0_f64;
                    for &val in &scratch.vec_work1[..len] {
                        let s = val * inv;
                        sq += s * s;
                    }
                    max_col * sq.sqrt()
                };
                if norm <= rank_factor * col_scale[k].max(1e-300) {
                    return Err(WindsolarError::SingularMatrix {
                        context: "linalg::qr_least_squares (rank deficient)",
                    });
                }
                let x0 = scratch.vec_work1[0];
                let alpha = if x0 >= 0.0 { -norm } else { norm };
                let v0 = x0 - alpha;

                scratch.vec_work1[0] = 1.0;
                let inv_v0 = 1.0 / v0;
                for slot in &mut scratch.vec_work1[1..len] {
                    *slot *= inv_v0;
                }
                let v_norm_sq =
                    1.0 + dot_raw_unrolled4(&scratch.vec_work1[1..len], &scratch.vec_work1[1..len]);
                let beta = 2.0 / v_norm_sq;
                scratch.wy_tau[p] = beta;

                // Record column p of V (unit lower-triangular in panel_rows x nb).
                for i in 0..len {
                    scratch.wy_v[(p + i) * nb + p] = scratch.vec_work1[i];
                }

                r[k * n + k] = alpha;
                for i in (k + 1)..m {
                    r[i * n + k] = 0.0;
                }

                // Update remaining columns inside the panel: k+1..k1.
                let panel_trail = k1 - (k + 1);
                if panel_trail > 0 {
                    scratch.vec_work2[..panel_trail].fill(0.0);
                    for (i, &vi) in scratch.vec_work1[..len].iter().enumerate() {
                        if vi != 0.0 {
                            let row = &r[(k + i) * n + k + 1..(k + i) * n + k1];
                            axpy_raw_unrolled4(&mut scratch.vec_work2[..panel_trail], vi, row);
                        }
                    }
                    for (i, &vi) in scratch.vec_work1[..len].iter().enumerate() {
                        if vi != 0.0 {
                            let row = &mut r[(k + i) * n + k + 1..(k + i) * n + k1];
                            axpy_raw_unrolled4(row, -beta * vi, &scratch.vec_work2[..panel_trail]);
                        }
                    }
                }

                // Apply to RHS directly.
                let dot_b = dot_raw_unrolled4(&scratch.vec_work1[..len], &qty[k..m]);
                axpy_raw_unrolled4(&mut qty[k..m], -beta * dot_b, &scratch.vec_work1[..len]);
            }

            // 2. Apply Compact WY block reflector I - V T^T V^T to trailing C = R[k0..m, k1..n].
            if k1 < n {
                let trail = n - k1;
                scratch.wy_t.resize(nb * nb, 0.0);
                scratch.wy_t[..nb * nb].fill(0.0);
                scratch.wy_t[0] = scratch.wy_tau[0];

                // Build upper-triangular T (DLARFT) for Q = I - V T V^T.
                for j in 1..nb {
                    let tau_j = scratch.wy_tau[j];
                    // z[0..j] = -tau_j * V[j..panel_rows, 0..j]^T * V[j..panel_rows, j].
                    scratch.vec_work2[..j].fill(0.0);
                    for row_idx in j..panel_rows {
                        let v_rj = scratch.wy_v[row_idx * nb + j];
                        if v_rj != 0.0 {
                            let v_row = &scratch.wy_v[row_idx * nb..row_idx * nb + j];
                            axpy_raw_unrolled4(&mut scratch.vec_work2[..j], -tau_j * v_rj, v_row);
                        }
                    }
                    // T[0..j, j] = T[0..j, 0..j] * z[0..j] (upper-triangular matvec).
                    for i in 0..j {
                        let dot = dot_raw_unrolled4(
                            &scratch.wy_t[i * nb + i..i * nb + j],
                            &scratch.vec_work2[i..j],
                        );
                        scratch.wy_t[i * nb + j] = dot;
                    }
                    scratch.wy_t[j * nb + j] = tau_j;
                }

                // Pack V^T (nb x panel_rows) contiguously for blocked GEMM W = V^T * C.
                scratch.wy_v_t.resize(nb * panel_rows, 0.0);
                for row_idx in 0..panel_rows {
                    let v_row = &scratch.wy_v[row_idx * nb..(row_idx + 1) * nb];
                    for (col_idx, &val) in v_row.iter().enumerate() {
                        scratch.wy_v_t[col_idx * panel_rows + row_idx] = val;
                    }
                }

                // Step A: W = V^T * C (nb x trail).
                scratch.wy_w.resize(nb * trail, 0.0);
                scratch.wy_w[..nb * trail].fill(0.0);
                gemm_blocked_add(
                    nb,
                    trail,
                    panel_rows,
                    1.0,
                    &scratch.wy_v_t[..nb * panel_rows],
                    panel_rows,
                    &r[k0 * n + k1..],
                    n,
                    &mut scratch.wy_w[..nb * trail],
                    trail,
                    &mut scratch.b_pack,
                );

                // Step B: W <- T^T * W in-place (j from nb-1 down to 0).
                for j in (0..nb).rev() {
                    let t_jj = scratch.wy_t[j * nb + j];
                    let (w_top, w_bot) = scratch.wy_w.split_at_mut(j * trail);
                    let w_j = &mut w_bot[..trail];
                    for val in w_j.iter_mut() {
                        *val *= t_jj;
                    }
                    for i in 0..j {
                        let t_ij = scratch.wy_t[i * nb + j];
                        if t_ij != 0.0 {
                            axpy_raw_unrolled4(w_j, t_ij, &w_top[i * trail..(i + 1) * trail]);
                        }
                    }
                }

                // Step C: C -= V * W (panel_rows x trail) via 4x4 register-tiled blocked GEMM.
                gemm_blocked_add(
                    panel_rows,
                    trail,
                    nb,
                    -1.0,
                    &scratch.wy_v[..panel_rows * nb],
                    nb,
                    &scratch.wy_w[..nb * trail],
                    trail,
                    &mut r[k0 * n + k1..],
                    n,
                    &mut scratch.b_pack,
                );
            }
        }
    }

    // Back-substitution on upper-triangular R[0..n, 0..n].
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let dot = dot_raw_unrolled4(&r[i * n + i + 1..i * n + n], &x[i + 1..n]);
        let sum = qty[i] - dot;
        let diag = r[i * n + i];
        if diag.abs() <= rank_factor * col_scale[i].max(1e-300) {
            return Err(WindsolarError::SingularMatrix {
                context: "linalg::qr_least_squares",
            });
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Solves an overdetermined or square linear least-squares problem $\min_x \|A x - b\|_2$
/// via Householder QR factorization (Compact WY cache-blocked for $n > 64$).
pub fn qr_least_squares(a: &DenseMatrix, b: &[f64]) -> Result<Vec<f64>> {
    let mut scratch = LinalgScratch::new();
    qr_least_squares_with_scratch(a, b, &mut scratch)
}

/// Computes eigenvalues (descending) and orthonormal eigenvectors (columns of returned
/// matrix) of a real symmetric matrix using cyclic Jacobi rotations to `tol = 1e-13`.
pub fn jacobi_eigen_symmetric(a: &DenseMatrix) -> Result<(Vec<f64>, DenseMatrix)> {
    let n = a.nrows();
    if n == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "linalg::jacobi_eigen_symmetric",
        });
    }
    if n != a.ncols() {
        return Err(WindsolarError::DimensionMismatch {
            expected: n,
            actual: a.ncols(),
            context: "linalg::jacobi_eigen_symmetric",
        });
    }
    let mut d = a.data.clone();
    // Symmetrize slightly asymmetric numerical inputs after verifying symmetry
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (d[i * n + j] - d[j * n + i]).abs();
            if diff > 1e-8 * (1.0 + d[i * n + j].abs().max(d[j * n + i].abs())) {
                return Err(WindsolarError::InvalidInput {
                    field: "matrix",
                    reason: format!("matrix is not symmetric at ({i}, {j})"),
                });
            }
            let avg = 0.5 * (d[i * n + j] + d[j * n + i]);
            d[i * n + j] = avg;
            d[j * n + i] = avg;
        }
    }

    let mut mat_scale = 0.0_f64;
    for &val in &d {
        mat_scale = mat_scale.max(val.abs());
    }
    let tol_conv = 1e-13 * mat_scale;
    let tol_fail = 1e-10 * mat_scale;

    let mut v = DenseMatrix::identity(n)?;
    let max_sweeps = 100 * n * n + 50;
    let mut max_off = 0.0_f64;

    if mat_scale > 0.0 {
        for _sweep in 0..max_sweeps {
            max_off = 0.0;
            let mut p = 0;
            let mut q = 0;
            for i in 0..n {
                for j in (i + 1)..n {
                    let val = d[i * n + j].abs();
                    if val > max_off {
                        max_off = val;
                        p = i;
                        q = j;
                    }
                }
            }
            if max_off <= tol_conv {
                break;
            }

            let app = d[p * n + p];
            let aqq = d[q * n + q];
            let apq = d[p * n + q];
            let tau = (aqq - app) / (2.0 * apq);
            let hypot_tau = 1.0_f64.hypot(tau);
            let t = if tau >= 0.0 {
                1.0 / (tau + hypot_tau)
            } else {
                -1.0 / (-tau + hypot_tau)
            };
            let c = 1.0 / 1.0_f64.hypot(t);
            let s = t * c;

            d[p * n + p] = app - t * apq;
            d[q * n + q] = aqq + t * apq;
            d[p * n + q] = 0.0;
            d[q * n + p] = 0.0;

            for k in 0..n {
                if k != p && k != q {
                    let dkp = d[k * n + p];
                    let dkq = d[k * n + q];
                    let new_kp = c * dkp - s * dkq;
                    let new_kq = s * dkp + c * dkq;
                    d[k * n + p] = new_kp;
                    d[p * n + k] = new_kp;
                    d[k * n + q] = new_kq;
                    d[q * n + k] = new_kq;
                }
            }
            for k in 0..n {
                let vkp = v.data[k * n + p];
                let vkq = v.data[k * n + q];
                v.data[k * n + p] = c * vkp - s * vkq;
                v.data[k * n + q] = s * vkp + c * vkq;
            }
        }
    }

    if max_off > tol_fail {
        return Err(WindsolarError::ConvergenceFailed {
            algorithm: "linalg::jacobi_eigen_symmetric",
            iterations: max_sweeps,
            residual: max_off,
        });
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        d[j * n + j]
            .partial_cmp(&d[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut evals = Vec::with_capacity(n);
    let mut evecs = DenseMatrix::zeros(n, n)?;
    for (col_new, &col_old) in order.iter().enumerate() {
        evals.push(d[col_old * n + col_old]);
        for row in 0..n {
            evecs.data[row * n + col_new] = v.data[row * n + col_old];
        }
    }
    Ok((evals, evecs))
}

/// Solves a tridiagonal linear system in $O(n)$ time via the Thomas algorithm.
///
/// `lower` has length $n - 1$, `diag` has length $n$, `upper` has length $n - 1$,
/// and `rhs` has length $n$.
pub fn solve_tridiagonal(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>> {
    let n = diag.len();
    if n == 0 {
        return Err(WindsolarError::EmptySeries {
            context: "linalg::solve_tridiagonal",
        });
    }
    if rhs.len() != n {
        return Err(WindsolarError::DimensionMismatch {
            expected: n,
            actual: rhs.len(),
            context: "linalg::solve_tridiagonal (rhs)",
        });
    }
    if lower.len() != n - 1 {
        return Err(WindsolarError::DimensionMismatch {
            expected: n - 1,
            actual: lower.len(),
            context: "linalg::solve_tridiagonal (lower)",
        });
    }
    if upper.len() != n - 1 {
        return Err(WindsolarError::DimensionMismatch {
            expected: n - 1,
            actual: upper.len(),
            context: "linalg::solve_tridiagonal (upper)",
        });
    }
    check_slice_finite("lower", lower)?;
    check_slice_finite("diag", diag)?;
    check_slice_finite("upper", upper)?;
    check_slice_finite("rhs", rhs)?;

    let mut mat_scale = 0.0_f64;
    for &v in diag.iter().chain(lower.iter()).chain(upper.iter()) {
        mat_scale = mat_scale.max(v.abs());
    }
    if mat_scale == 0.0 {
        return Err(WindsolarError::SingularMatrix {
            context: "linalg::solve_tridiagonal",
        });
    }
    let pivot_tol = 1e-15 * mat_scale;

    if n == 1 {
        if diag[0].abs() <= pivot_tol {
            return Err(WindsolarError::SingularMatrix {
                context: "linalg::solve_tridiagonal",
            });
        }
        return Ok(vec![rhs[0] / diag[0]]);
    }

    let mut c_prime = vec![0.0; n - 1];
    let mut d_prime = vec![0.0; n];

    if diag[0].abs() <= pivot_tol {
        return Err(WindsolarError::SingularMatrix {
            context: "linalg::solve_tridiagonal",
        });
    }
    c_prime[0] = upper[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];

    for i in 1..n {
        let denom = diag[i] - lower[i - 1] * c_prime[i - 1];
        if denom.abs() <= pivot_tol || !denom.is_finite() {
            return Err(WindsolarError::SingularMatrix {
                context: "linalg::solve_tridiagonal",
            });
        }
        if i < n - 1 {
            c_prime[i] = upper[i] / denom;
        }
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    Ok(x)
}

/// Computes $\ln \sum_i \exp(x_i)$ without overflow or underflow.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(WindsolarError::EmptySeries {
            context: "linalg::log_sum_exp",
        });
    }
    check_slice_finite("values", values)?;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = KahanSum::new();
    for &v in values {
        sum.add((v - max_v).exp());
    }
    Ok(max_v + sum.total().ln())
}

// 9-term Lanczos coefficients (g = 7, n = 9) accurate to < 2e-15 relative error.
const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Computes the natural logarithm of the Gamma function $\ln \Gamma(z)$ for $z > 0$
/// via the 9-term Lanczos approximation ($g = 7$, relative error $< 2 \times 10^{-15}$).
pub fn ln_gamma(z: f64) -> Result<f64> {
    check_positive("z", z)?;
    if z < 0.5 {
        // Euler reflection formula: Gamma(z) Gamma(1 - z) = pi / sin(pi z)
        let sin_pi_z = (std::f64::consts::PI * z).sin();
        if sin_pi_z <= 0.0 {
            return Err(WindsolarError::InvalidInput {
                field: "z",
                reason: "reflection formula denominator non-positive".to_string(),
            });
        }
        let lg1 = ln_gamma(1.0 - z)?;
        return Ok(std::f64::consts::PI.ln() - sin_pi_z.ln() - lg1);
    }
    let zm1 = z - 1.0;
    let mut x = LANCZOS_COEFFS[0];
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + LANCZOS_G + 0.5;
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    Ok(half_ln_2pi + (zm1 + 0.5) * t.ln() - t + x.ln())
}

/// Computes the Gamma function $\Gamma(z)$ for $z > 0$ via the 9-term Lanczos
/// approximation (relative accuracy $< 2 \times 10^{-15}$).
pub fn gamma(z: f64) -> Result<f64> {
    check_positive("z", z)?;
    // Use direct reflection for small z, direct Lanczos for moderate z to maximize precision.
    if z < 0.5 {
        let g1 = gamma(1.0 - z)?;
        return Ok(std::f64::consts::PI / ((std::f64::consts::PI * z).sin() * g1));
    }
    if z > 171.624 {
        return Err(WindsolarError::OutOfRange {
            field: "z",
            value: z,
            min: f64::MIN_POSITIVE,
            max: 171.624,
        });
    }
    let lg = ln_gamma(z)?;
    let val = lg.exp();
    if !val.is_finite() {
        return Err(WindsolarError::OutOfRange {
            field: "z",
            value: z,
            min: f64::MIN_POSITIVE,
            max: 171.624,
        });
    }
    Ok(val)
}

/// Computes $\ln B(a, b) = \ln \Gamma(a) + \ln \Gamma(b) - \ln \Gamma(a + b)$ for $a, b > 0$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    check_positive("a", a)?;
    check_positive("b", b)?;
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1} e^{-t}\,dt$.
pub fn regularized_incomplete_gamma_p(a: f64, x: f64) -> Result<f64> {
    check_positive("a", a)?;
    check_finite("x", x)?;
    if x < 0.0 {
        return Err(WindsolarError::OutOfRange {
            field: "x",
            value: x,
            min: 0.0,
            max: f64::INFINITY,
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let lga = ln_gamma(a)?;
    if x < a + 1.0 {
        // Series representation
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..2000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                let p = sum * (-x + a * x.ln() - lga).exp();
                return Ok(p.clamp(0.0, 1.0));
            }
        }
        Err(WindsolarError::ConvergenceFailed {
            algorithm: "linalg::regularized_incomplete_gamma_p",
            iterations: 2000,
            residual: term.abs(),
        })
    } else {
        let q = incomplete_gamma_cf(a, x, lga)?;
        Ok((1.0 - q).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x)$.
pub fn regularized_incomplete_gamma_q(a: f64, x: f64) -> Result<f64> {
    check_positive("a", a)?;
    check_finite("x", x)?;
    if x < 0.0 {
        return Err(WindsolarError::OutOfRange {
            field: "x",
            value: x,
            min: 0.0,
            max: f64::INFINITY,
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let lga = ln_gamma(a)?;
    if x < a + 1.0 {
        let p = regularized_incomplete_gamma_p(a, x)?;
        Ok((1.0 - p).clamp(0.0, 1.0))
    } else {
        incomplete_gamma_cf(a, x, lga)
    }
}

fn incomplete_gamma_cf(a: f64, x: f64, lga: f64) -> Result<f64> {
    const FPMIN: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=2000 {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            let q = (-x + a * x.ln() - lga).exp() * h;
            return Ok(q.clamp(0.0, 1.0));
        }
    }
    Err(WindsolarError::ConvergenceFailed {
        algorithm: "linalg::incomplete_gamma_cf",
        iterations: 2000,
        residual: 1.0,
    })
}

/// Regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1], a > 0, b > 0$
/// via Lentz's continued fraction algorithm (precision $< 10^{-13}$).
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> Result<f64> {
    check_positive("a", a)?;
    check_positive("b", b)?;
    check_finite("x", x)?;
    if !(0.0..=1.0).contains(&x) {
        return Err(WindsolarError::OutOfRange {
            field: "x",
            value: x,
            min: 0.0,
            max: 1.0,
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let lb = ln_beta(a, b)?;
    let bt = (a * x.ln() + b * (1.0 - x).ln() - lb).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        let cf = beta_continued_fraction(a, b, x)?;
        Ok((bt * cf / a).clamp(0.0, 1.0))
    } else {
        let cf = beta_continued_fraction(b, a, 1.0 - x)?;
        Ok((1.0 - bt * cf / b).clamp(0.0, 1.0))
    }
}

fn beta_continued_fraction(a: f64, b: f64, x: f64) -> Result<f64> {
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=2000 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            return Ok(h);
        }
    }
    Err(WindsolarError::ConvergenceFailed {
        algorithm: "linalg::beta_continued_fraction",
        iterations: 2000,
        residual: 1.0,
    })
}

/// Error function $\operatorname{erf}(x)$ accurate to $< 10^{-14}$ across $\mathbb{R}$,
/// computed via the regularized incomplete gamma identity $\operatorname{erf}(x) = \operatorname{sgn}(x) P(1/2, x^2)$.
pub fn erf(x: f64) -> Result<f64> {
    check_finite("x", x)?;
    if x == 0.0 {
        return Ok(0.0);
    }
    let ax = x.abs();
    if ax >= 6.0 {
        return Ok(x.signum());
    }
    let p = regularized_incomplete_gamma_p(0.5, ax * ax)?;
    Ok(x.signum() * p)
}

/// Standard normal CDF $\Phi(z) = \frac{1}{2}\big(1 + \operatorname{erf}(z/\sqrt{2})\big)$,
/// evaluated via the complementary incomplete gamma $Q(1/2, z^2/2)$ in the left tail
/// to preserve full relative precision down to $z \approx -37$ without cancellation.
pub fn normal_cdf(z: f64) -> Result<f64> {
    check_finite("z", z)?;
    if z == 0.0 {
        return Ok(0.5);
    }
    let half_z2 = 0.5 * z * z;
    if !half_z2.is_finite() {
        return Ok(if z > 0.0 { 1.0 } else { 0.0 });
    }
    if z < 0.0 {
        let q = regularized_incomplete_gamma_q(0.5, half_z2)?;
        Ok((0.5 * q).clamp(0.0, 0.5))
    } else {
        let p = regularized_incomplete_gamma_p(0.5, half_z2)?;
        Ok((0.5 * (1.0 + p)).clamp(0.5, 1.0))
    }
}

/// Standard normal inverse CDF $\Phi^{-1}(p)$ for $p \in (0, 1)$ using Acklam's
/// rational approximation followed by one Halley refinement step (precision $< 10^{-15}$).
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    check_finite("p", p)?;
    if !(0.0 < p && p < 1.0) {
        return Err(WindsolarError::OutOfRange {
            field: "p",
            value: p,
            min: f64::MIN_POSITIVE,
            max: 1.0 - f64::EPSILON,
        });
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley step to polish from ~1e-9 to full binary64 precision (~1e-15).
    let cdf = normal_cdf(x)?;
    let err = cdf - p;
    let pdf = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    if pdf > 0.0 {
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Student's $t$ cumulative distribution function with `df > 0` degrees of freedom.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    check_finite("t", t)?;
    check_positive("df", df)?;
    let x = df / (df + t * t);
    let ib = regularized_incomplete_beta(0.5 * df, 0.5, x)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Chi-square cumulative distribution function with `df > 0` degrees of freedom.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    check_finite("x", x)?;
    check_positive("df", df)?;
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_incomplete_gamma_p(0.5 * df, 0.5 * x)
}

/// Snedecor's $F$ cumulative distribution function with degrees of freedom `(df1, df2)`.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    check_finite("x", x)?;
    check_positive("df1", df1)?;
    check_positive("df2", df2)?;
    if x <= 0.0 {
        return Ok(0.0);
    }
    let num = df1 * x;
    if !num.is_finite() {
        return Ok(1.0);
    }
    let denom = num + df2;
    let z = if denom.is_finite() {
        num / denom
    } else {
        1.0 / (1.0 + (df2 / df1) / x)
    };
    regularized_incomplete_beta(0.5 * df1, 0.5 * df2, z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kahan_sum_preserves_precision() {
        let mut ks = KahanSum::new();
        ks.add(1e16);
        for _ in 0..10_000 {
            ks.add(1.0);
        }
        assert!((ks.total() - (1e16 + 10_000.0)).abs() < 1e-6);
    }

    #[test]
    fn lu_cholesky_qr_and_tridiagonal_match() {
        let a = DenseMatrix::from_vec(3, 3, vec![4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0])
            .ok()
            .unwrap_or_else(|| unreachable!());
        let b = vec![5.0, 6.0, 5.0];
        let x_lu = lu_solve(&a, &b).ok().unwrap_or_else(|| unreachable!());
        let x_chol = cholesky_solve(&a, &b)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let x_qr = qr_least_squares(&a, &b)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let x_tri = solve_tridiagonal(&[1.0, 1.0], &[4.0, 4.0, 4.0], &[1.0, 1.0], &b)
            .ok()
            .unwrap_or_else(|| unreachable!());
        for i in 0..3 {
            assert!((x_lu[i] - 1.0).abs() < 1e-13);
            assert!((x_chol[i] - 1.0).abs() < 1e-13);
            assert!((x_qr[i] - 1.0).abs() < 1e-13);
            assert!((x_tri[i] - 1.0).abs() < 1e-13);
        }
    }

    #[test]
    fn jacobi_eigen_recovers_symmetric_spectrum() {
        let a = DenseMatrix::from_vec(3, 3, vec![3.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 3.0])
            .ok()
            .unwrap_or_else(|| unreachable!());
        let (evals, evecs) = jacobi_eigen_symmetric(&a)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let expected = [
            3.0 + std::f64::consts::SQRT_2,
            3.0,
            3.0 - std::f64::consts::SQRT_2,
        ];
        for (got, exp) in evals.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-12);
        }
        // Check A V = V diag(evals)
        let av = a.matmul(&evecs).ok().unwrap_or_else(|| unreachable!());
        for i in 0..3 {
            for (j, &ev) in evals.iter().enumerate() {
                let lhs = av.get(i, j).ok().unwrap_or(0.0);
                let rhs = evecs.get(i, j).ok().unwrap_or(0.0) * ev;
                assert!((lhs - rhs).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn cubic_spline_reproduces_cubic_polynomial_with_not_a_knot() {
        let xs: [f64; 5] = [0.0, 1.0, 2.5, 4.0, 6.0];
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| 2.0 * x.powi(3) - 3.0 * x.powi(2) + 0.5 * x - 1.0)
            .collect();
        let sp = CubicSpline::fit(&xs, &ys, SplineBoundary::NotAKnot)
            .ok()
            .unwrap_or_else(|| unreachable!());
        for &xq in &[0.3_f64, 1.7, 3.2, 5.4] {
            let exact = 2.0 * xq.powi(3) - 3.0 * xq.powi(2) + 0.5 * xq - 1.0;
            let got = sp.eval(xq).ok().unwrap_or(f64::NAN);
            assert!((got - exact).abs() < 1e-11, "got={got} exact={exact}");
        }
    }

    #[test]
    fn gamma_and_distributions_match_known_values() {
        assert!((gamma(0.5).ok().unwrap_or(0.0) - std::f64::consts::PI.sqrt()).abs() < 1e-14);
        assert!((gamma(5.0).ok().unwrap_or(0.0) - 24.0).abs() < 1e-13);
        let z = normal_inv_cdf(0.975).ok().unwrap_or(0.0);
        assert!((z - 1.959_963_984_540_054).abs() < 1e-12);
        let p = normal_cdf(z).ok().unwrap_or(0.0);
        assert!((p - 0.975).abs() < 1e-12);
        // Chi2(2) CDF at x = 2 is 1 - e^{-1}
        let c2 = chi2_cdf(2.0, 2.0).ok().unwrap_or(0.0);
        assert!((c2 - (1.0 - (-1.0_f64).exp())).abs() < 1e-13);
        // Student t(1) = Cauchy: CDF(1) = 0.75
        let t1 = student_t_cdf(1.0, 1.0).ok().unwrap_or(0.0);
        assert!((t1 - 0.75).abs() < 1e-13);
    }

    #[test]
    fn blocked_dense_matmul_cholesky_lu_and_qr_above_64_match_exact() {
        // Test non-multiple-of-4 dimensions > 64 to exercise every tile and tail branch.
        let n = 83_usize;
        let m = 115_usize;
        let mut a_data = vec![0.0_f64; n * n];
        let mut b_data = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a_data[i * n + j] = ((i * 7 + j * 13) % 19) as f64 * 0.1 - 0.9;
                b_data[i * n + j] = ((i * 11 + j * 5) % 23) as f64 * 0.1 - 1.1;
            }
        }
        let a = DenseMatrix::from_vec(n, n, a_data)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let b = DenseMatrix::from_vec(n, n, b_data)
            .ok()
            .unwrap_or_else(|| unreachable!());

        // 1. Blocked GEMM vs naive reference
        let c = a.matmul(&b).ok().unwrap_or_else(|| unreachable!());
        let mut max_mm_err = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let mut ref_val = 0.0;
                for k in 0..n {
                    ref_val += a.data[i * n + k] * b.data[k * n + j];
                }
                let err = (c.data[i * n + j] - ref_val).abs();
                max_mm_err = max_mm_err.max(err);
            }
        }
        assert!(max_mm_err < 1e-11, "blocked matmul err = {max_mm_err}");

        // 2. Build SPD matrix S = A^T A + n * I and check blocked Cholesky & blocked LU
        let at = a.transpose().ok().unwrap_or_else(|| unreachable!());
        let mut spd = at.matmul(&a).ok().unwrap_or_else(|| unreachable!());
        for i in 0..n {
            spd.data[i * n + i] += n as f64;
        }
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin()).collect();
        let rhs = spd.matvec(&x_true).ok().unwrap_or_else(|| unreachable!());

        let mut scratch = LinalgScratch::with_capacity(m, n);
        let mut factor_buf = DenseMatrix::zeros(0, 0)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let x_chol = cholesky_solve_with_scratch(&spd, &rhs, &mut factor_buf, &mut scratch)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let x_lu = lu_solve_with_scratch(&spd, &rhs, &mut scratch)
            .ok()
            .unwrap_or_else(|| unreachable!());

        // Verify L * L^T == S
        let lt = factor_buf
            .transpose()
            .ok()
            .unwrap_or_else(|| unreachable!());
        let mut recon = DenseMatrix::zeros(0, 0)
            .ok()
            .unwrap_or_else(|| unreachable!());
        factor_buf
            .matmul_into_with_scratch(&lt, &mut recon, &mut scratch)
            .ok()
            .unwrap_or_else(|| unreachable!());
        for i in 0..(n * n) {
            assert!((recon.data[i] - spd.data[i]).abs() < 1e-10);
        }
        for i in 0..n {
            assert!(
                (x_chol[i] - x_true[i]).abs() < 1e-11,
                "chol mismatch at {i}: {} vs {}",
                x_chol[i],
                x_true[i]
            );
            assert!(
                (x_lu[i] - x_true[i]).abs() < 1e-11,
                "lu mismatch at {i}: {} vs {}",
                x_lu[i],
                x_true[i]
            );
        }

        // 3. Overdetermined Compact WY blocked QR (115 x 83)
        let mut rect_data = vec![0.0_f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let base = (((i * 17 + j * 29) % 31) as f64 - 15.0) * 0.05;
                rect_data[i * n + j] = if i == j { base + 5.0 } else { base };
            }
        }
        let rect = DenseMatrix::from_vec(m, n, rect_data)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let y_exact = rect.matvec(&x_true).ok().unwrap_or_else(|| unreachable!());
        let x_qr = qr_least_squares_with_scratch(&rect, &y_exact, &mut scratch)
            .ok()
            .unwrap_or_else(|| unreachable!());
        for i in 0..n {
            assert!(
                (x_qr[i] - x_true[i]).abs() < 1e-10,
                "qr mismatch at {i}: {} vs {}",
                x_qr[i],
                x_true[i]
            );
        }
    }
}
