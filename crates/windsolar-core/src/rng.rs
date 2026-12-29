//! Deterministic, zero-dependency pseudorandom number generators and statistical
//! samplers for reproducible parallel block-bootstrap and Monte Carlo simulation.
//!
//! Uses `SplitMix64` for seed expansion and `Xoshiro256PlusPlus` / `Xoshiro256StarStar`
//! (Blackman & Vigna, 2018) for 256-bit parallel stream generation.

use crate::error::{check_finite, check_positive, Result, WindsolarError};

/// 64-bit `SplitMix64` generator used exclusively for seeding independent
/// 256-bit Xoshiro streams across sites and worker threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new `SplitMix64` initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the state and returns the next scrambled `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// 256-bit `xoshiro256++` pseudorandom number generator (Blackman & Vigna, 2018).
///
/// Period $2^{256} - 1$. Supports deterministic per-site stream derivation so
/// multi-threaded `std::thread::scope` runs produce bitwise-identical outputs
/// regardless of thread count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Initializes a stream from a single 64-bit seed via `SplitMix64`.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    /// Derives an independent stream for `(master_seed, stream_id)`.
    #[must_use]
    pub fn from_seed_and_stream(master_seed: u64, stream_id: u64) -> Self {
        let mixed = master_seed ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::from_seed(mixed)
    }

    /// Generates the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ using the top 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const INV_2_POW_53: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_POW_53
    }

    /// Generates an unbiased uniform integer in `0..bound` using Lemire's
    /// nearly-divisionless rejection method (zero modulo bias).
    #[inline]
    pub fn next_usize_bounded(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(WindsolarError::InvalidInput {
                field: "bound",
                reason: "upper bound must be strictly positive".to_string(),
            });
        }
        if bound == 1 {
            return Ok(0);
        }
        let s = bound as u64;
        let mut x = self.next_u64();
        let mut m = (x as u128) * (s as u128);
        let mut l = m as u64;
        if l < s {
            let t = s.wrapping_neg() % s;
            while l < t {
                x = self.next_u64();
                m = (x as u128) * (s as u128);
                l = m as u64;
            }
        }
        Ok((m >> 64) as usize)
    }

    /// Advances the generator by $2^{128}$ steps for non-overlapping parallel streams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0_u64;
        let mut s1 = 0_u64;
        let mut s2 = 0_u64;
        let mut s3 = 0_u64;
        for &word in &JUMP {
            for bit in 0..64 {
                if (word & (1_u64 << bit)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
            }
        }
        self.s = [s0, s1, s2, s3];
    }

    /// Samples a positive draw from $\text{Weibull}(k, c)$ via inverse-CDF transform:
    /// $V = c\,(-\ln(1 - U))^{1/k}$.
    pub fn sample_weibull(&mut self, shape_k: f64, scale_c: f64) -> Result<f64> {
        check_positive("shape_k", shape_k)?;
        check_positive("scale_c", scale_c)?;
        // 1 - U lies in (0, 1] strictly so ln(1 - U) <= 0; guard against u == 0 giving 0 speed.
        let mut u = self.next_f64();
        while u <= 0.0 {
            u = self.next_f64();
        }
        let neg_ln = -u.ln();
        Ok(scale_c * neg_ln.powf(1.0 / shape_k))
    }

    /// Samples a geometric length $L \ge 1$ with stop probability $q \in (0, 1]$
    /// ($\mathbb{P}(L = m) = (1 - q)^{m - 1} q$, $\mathbb{E}[L] = 1/q$),
    /// used in the Politis & Romano (1994) stationary block bootstrap.
    pub fn sample_geometric(&mut self, stop_prob: f64) -> Result<usize> {
        check_finite("stop_prob", stop_prob)?;
        if !(0.0 < stop_prob && stop_prob <= 1.0) {
            return Err(WindsolarError::OutOfRange {
                field: "stop_prob",
                value: stop_prob,
                min: f64::MIN_POSITIVE,
                max: 1.0,
            });
        }
        if stop_prob == 1.0 {
            return Ok(1);
        }
        let mut u = self.next_f64();
        while u <= 0.0 {
            u = self.next_f64();
        }
        let k = (u.ln() / (-stop_prob).ln_1p()).floor();
        if !k.is_finite() || k < 0.0 {
            Ok(1)
        } else if k >= (usize::MAX - 1) as f64 {
            Ok(usize::MAX)
        } else {
            Ok((k as usize) + 1)
        }
    }

    /// Samples a standard normal $Z \sim \mathcal{N}(0, 1)$ via the Box-Muller transform.
    pub fn sample_standard_normal(&mut self) -> f64 {
        let mut u1 = self.next_f64();
        while u1 <= f64::MIN_POSITIVE {
            u1 = self.next_f64();
        }
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Samples from $\text{Gamma}(\alpha, \theta)$ (shape $\alpha > 0$, scale $\theta > 0$)
    /// via Marsaglia & Tsang (2000).
    pub fn sample_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        check_positive("shape", shape)?;
        check_positive("scale", scale)?;
        if shape < 1.0 {
            let g = self.sample_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= f64::MIN_POSITIVE {
                u = self.next_f64();
            }
            return Ok(scale * g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.sample_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u > 0.0 && u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Samples from $\text{Beta}(\alpha, \beta)$ for $\alpha > 0, \beta > 0$.
    pub fn sample_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.sample_gamma(alpha, 1.0)?;
        let y = self.sample_gamma(beta, 1.0)?;
        let denom = x + y;
        if denom <= 0.0 {
            Ok(0.5)
        } else {
            Ok((x / denom).clamp(0.0, 1.0))
        }
    }

    /// Samples from Student's $t$ distribution with `df > 0` degrees of freedom.
    pub fn sample_student_t(&mut self, df: f64) -> Result<f64> {
        check_positive("df", df)?;
        let z = self.sample_standard_normal();
        let mut chi2 = self.sample_gamma(0.5 * df, 2.0)?;
        let mut tries = 0_usize;
        while chi2 <= 0.0 && tries < 64 {
            chi2 = self.sample_gamma(0.5 * df, 2.0)?;
            tries += 1;
        }
        if chi2 <= 0.0 {
            return Err(WindsolarError::InvalidInput {
                field: "df",
                reason: "chi-square denominator underflowed for extreme df".to_string(),
            });
        }
        Ok(z / (chi2 / df).sqrt())
    }

    /// Samples a probability simplex vector from $\text{Dirichlet}(\alpha_1, \dots, \alpha_k)$.
    pub fn sample_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(WindsolarError::EmptySeries {
                context: "Xoshiro256PlusPlus::sample_dirichlet",
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0;
        for &a in alphas {
            let g = self.sample_gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 {
            let inv = 1.0 / (alphas.len() as f64);
            draws.fill(inv);
        } else {
            for v in &mut draws {
                *v /= sum;
            }
        }
        Ok(draws)
    }
}

/// 256-bit `xoshiro256**` pseudorandom number generator (Blackman & Vigna, 2018).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Initializes a stream from a single 64-bit seed via `SplitMix64`.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    /// Generates the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ using the top 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const INV_2_POW_53: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_POW_53
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{gamma, WelfordAccumulator};

    #[test]
    fn bounded_and_geometric_samplers_are_well_calibrated() {
        let mut rng = Xoshiro256PlusPlus::from_seed(42);
        let mut counts = [0_usize; 7];
        for _ in 0..70_000 {
            let idx = rng.next_usize_bounded(7).ok().unwrap_or(0);
            counts[idx] += 1;
        }
        for c in counts {
            assert!((c as f64 - 10_000.0).abs() < 400.0);
        }

        let q = 0.05;
        let mut wf = WelfordAccumulator::new();
        for _ in 0..50_000 {
            let l = rng.sample_geometric(q).ok().unwrap_or(0);
            assert!(l >= 1);
            wf.push(l as f64);
        }
        let mean = wf.mean().unwrap_or(0.0);
        assert!((mean - 20.0).abs() < 0.3, "geom mean={mean}");
    }

    #[test]
    fn weibull_and_gamma_moments_match_theory() {
        let mut rng = Xoshiro256PlusPlus::from_seed(12345);
        let k = 2.2;
        let c = 8.5;
        let mut wf = WelfordAccumulator::new();
        for _ in 0..40_000 {
            let v = rng.sample_weibull(k, c).ok().unwrap_or(0.0);
            assert!(v > 0.0);
            wf.push(v);
        }
        let expected_mean = c * gamma(1.0 + 1.0 / k).ok().unwrap_or(1.0);
        assert!((wf.mean().unwrap_or(0.0) - expected_mean).abs() < 0.06);

        let mut wf_g = WelfordAccumulator::new();
        for _ in 0..40_000 {
            let g = rng.sample_gamma(3.5, 2.0).ok().unwrap_or(0.0);
            assert!(g > 0.0);
            wf_g.push(g);
        }
        assert!((wf_g.mean().unwrap_or(0.0) - 7.0).abs() < 0.08);
    }
}
